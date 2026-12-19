# SPDX-License-Identifier: Apache-2.0
"""Route SGLang's in-graph attention metadata build of the DSpark target-verify and draft steps to the fused one
(one launch each).

``install()`` wraps ``DeepseekV4HipRadixBackend.init_forward_metadata_in_graph`` (class level, once a process) and
routes one model's steps: the build of the target's span launches calls it for the verify steps, the build of the
draft's kernels for the draft steps (``install(draft=True)``); neither routes the other model's. A call takes the
fused build only when (1) its model's steps are routed, (2) the backend holds raw verify metadata of a backend /
step the fused build covers (``host.why_not``) and at most ``MAX_BATCH`` requests, (3) for the target, the monokernel
forward serves this step's graph key, and (4) the fused build agreed with SGLang's, bit for bit on every tensor
SGLang writes, at the first eager call of that (target / draft, batch) on every rank (``agreed``; a rank
disagreeing keeps SGLang's build for the life of the process). Everything else runs SGLang's own method.

That first eager call is a graph capture's warm-up: SGLang hands raw verify metadata on its graph path alone. A
verify step SGLang runs eagerly comes with its metadata already built, so on a server without decode graphs no
step takes the fused build; a routed model's first such step says so on each rank, once a reason.

A line of this module tells a step the fused build is not made for (``is SGLang's build by design``: another
batch size, a model that is not routed, a step the monokernel forward does not serve, an eager step) from one it
is made for and did not take (``keeps SGLang's build``: a fallback).
"""

import functools
import logging
import sys

import torch

from . import host as mdfused
from .compare import compare

_LOGGER = logging.getLogger(__name__)

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "DeepseekV4HipRadixBackend",
        "init_forward_metadata_in_graph(forward_batch)",
        "forward_metadata",
        "model_runner",
        "is_draft_worker",
    ),
    "srt/layers/dp_attention.py": ("get_dp_tp_group",),
    "srt/model_executor/forward_mode.py": ("ForwardMode", "TARGET_VERIFY"),
    "srt/distributed/parallel_state.py": ("world_size", "cpu_group"),
    "srt/kernel_plugins/amd/binding.py": ("shape_key", "_monokernel_unread_metadata"),
}
_INSTALLED = []
_ROUTED = set()  # the models whose steps are routed: "target verify", "draft"
_AGREED = {}
STATS = {"fused": 0, "sglang": 0, "why": {}}
_LOGGED = set()


def _log_once(key, msg, *args):
    if key not in _LOGGED:
        _LOGGED.add(key)
        _LOGGER.info(msg, *args)


def _by_design(why: str) -> bool:
    """Whether ``why`` is the reason of a step the fused build is not made for (no fallback)."""
    return why.startswith("batch ") or why in (
        "not raw verify metadata",
        "this model's steps are not routed",
        "step not served by the monokernel forward",
    )


def _is_raw(raw) -> bool:
    try:
        return isinstance(raw, sys.modules[mdfused.HIP].DSV4RawVerifyMetadata)
    except Exception:  # noqa: BLE001 (no HIP backend module: nothing raw)
        return False


def _verify_step(forward_batch) -> bool:
    """Whether an eager call is a verify step -- the mode of the target's verify steps and of the DSpark draft's,
    the steps the fused build stands in for -- and not another eager call of the backend (a prefill, a decode)."""
    try:
        from sglang.srt.model_executor.forward_mode import ForwardMode

        return forward_batch.forward_mode == ForwardMode.TARGET_VERIFY
    except Exception:  # noqa: BLE001 (not known: no line)
        return False


def _on_every_rank(ok: bool) -> bool:
    import torch.distributed as dist

    try:
        from sglang.srt.layers.dp_attention import get_dp_tp_group

        group = get_dp_tp_group()
    except Exception:  # noqa: BLE001 (no process group: a single-GPU test)
        return ok
    if group.world_size == 1:
        return ok
    t = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return bool(t.item())


def agreed(piece, why):
    """The verdict of ``piece``, made at its first eager call (``why()`` None: it agrees); None under a capture
    before any verdict (then SGLang's build runs)."""
    if piece not in _AGREED:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            reason = why()
        except Exception as e:  # noqa: BLE001 (a kernel that does not build)
            reason = f"{type(e).__name__}: {e}"
        _AGREED[piece] = _on_every_rank(reason is None)
        if reason is None and not _AGREED[piece]:
            reason = "another rank disagrees"
        _LOGGER.info(
            "DSV4 verify metadata %s: %s",
            piece,
            reason or "one launch, bit for bit SGLang's",
        )
    return _AGREED[piece]


def _served(be, fb) -> bool:
    """Whether the target model's monokernel forward runs this step (its graph key is served)."""
    try:
        from sglang.srt.kernel_plugins.amd.binding import shape_key

        served, _ = be.model_runner.model.__dict__.get(
            "_monokernel_unread_metadata", ((), ())
        )
        return shape_key(fb) in served
    except Exception:  # noqa: BLE001
        return False


def _first_check(orig, be, fb, raw):
    """None when the fused build equals SGLang's on this call, else the first difference."""
    be.forward_metadata = raw
    orig(be, fb)
    want = be.forward_metadata
    be.forward_metadata = raw
    got = mdfused.build(be, fb, raw)
    torch.cuda.synchronize()
    be.forward_metadata = raw
    bad = compare(want, got)
    return "; ".join(bad[:3]) if bad else None


MAX_BATCH = 1  # requests a step: one, the batch the monokernel forward serves (7 verify rows, 6 draft rows)


def _in_graph(orig, self, forward_batch, *args, **kwargs):
    raw = self.forward_metadata
    try:
        why = (
            "arguments" if args or kwargs else mdfused.why_not(self, forward_batch, raw)
        )
    except Exception as e:  # noqa: BLE001 (a backend or step this module does not know)
        why = f"{type(e).__name__}: {e}"[:200]
    draft = bool(getattr(self, "is_draft_worker", False))
    if why is None and ("draft" if draft else "target verify") not in _ROUTED:
        # the other model's build installed the routing: this model's steps are SGLang's
        why = "this model's steps are not routed"
    if why is None and raw.seq_lens.shape[0] > MAX_BATCH:
        why = f"batch {raw.seq_lens.shape[0]} > {MAX_BATCH}"
    if why is None and not draft and not _served(self, forward_batch):
        # the target's step must be one the monokernel forward serves; the draft's are routed only by the
        # build that made the draft's kernels for a step of one request
        why = "step not served by the monokernel forward"
    if why is None:
        piece = ("draft_meta" if draft else "verify_meta", raw.seq_lens.shape[0])
        ok = agreed(piece, lambda: _first_check(orig, self, forward_batch, raw))
        if ok:
            mdfused.in_graph(self, forward_batch)
            STATS["fused"] += 1
            if torch.cuda.is_current_stream_capturing():
                _log_once(
                    ("captured", piece),
                    "DSV4 verify metadata: the %s graph of %d requests captures the fused build "
                    "(one launch)",
                    "draft" if draft else "target verify",
                    raw.seq_lens.shape[0],
                )
            return None
        why = "no verdict yet" if ok is None else "disagreed at the first call"
    STATS["sglang"] += 1
    STATS["why"][why] = STATS["why"].get(why, 0) + 1
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and _is_raw(raw):
        _log_once(
            ("sglang", draft, raw.seq_lens.shape[0], why),
            "DSV4 verify metadata: the %s graph of %d requests "
            + (
                "is SGLang's build by design (%s)"
                if _by_design(why)
                else "keeps SGLang's build (%s)"
            ),
            "draft" if draft else "target verify",
            raw.seq_lens.shape[0],
            why,
        )
    elif (
        not capturing
        and not _is_raw(raw)
        and ("draft" if draft else "target verify") in _ROUTED
        and _verify_step(forward_batch)
    ):
        # a routed model's verify step that SGLang runs eagerly is said: SGLang built its metadata
        # before this build was asked, which is how SGLang makes an eager step (by design; any other
        # reason there is a fallback). Raw metadata outside a capture is the capture's warm-up: what
        # keeps SGLang's build there is said at the capture.
        _log_once(
            ("eager", draft, why),
            (
                "DSV4 verify metadata: %s steps outside a captured graph are SGLang's build by design "
                "(%s: SGLang hands raw verify metadata on its graph path alone)"
                if _by_design(why)
                else "DSV4 verify metadata: a %s step outside a captured graph keeps SGLang's build (%s)"
            )
            + "; said at this rank's first such step",
            "draft" if draft else "target verify",
            why,
        )
    return orig(self, forward_batch, *args, **kwargs)


def install(draft: bool = False):
    """Route one model's steps -- the target's verify steps, or with ``draft`` the draft's -- before that model's
    graphs are captured. The method is wrapped once a process."""
    _ROUTED.add("draft" if draft else "target verify")
    if _INSTALLED:
        return
    import importlib

    try:
        hip = importlib.import_module(mdfused.HIP)
        cls = hip.DeepseekV4HipRadixBackend
    except Exception as e:  # noqa: BLE001 (no HIP DSV4 backend in this SGLang: nothing to route)
        _LOGGER.info(
            "DSV4 verify metadata: not installed (%s: %s)", type(e).__name__, e
        )
        return
    orig = cls.init_forward_metadata_in_graph

    @functools.wraps(orig)
    def routed(self, forward_batch, *args, **kwargs):
        return _in_graph(orig, self, forward_batch, *args, **kwargs)

    cls.init_forward_metadata_in_graph = routed
    _INSTALLED.append(orig)
    _LOGGER.info(
        "DSV4 verify metadata: routing DeepseekV4HipRadixBackend.init_forward_metadata_in_graph "
        "(one launch where it agrees with SGLang's build)"
    )


def uninstall():
    if _INSTALLED:
        import importlib

        hip = importlib.import_module(mdfused.HIP)
        hip.DeepseekV4HipRadixBackend.init_forward_metadata_in_graph = _INSTALLED.pop()
    _ROUTED.clear()
    _AGREED.clear()
