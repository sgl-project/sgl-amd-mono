# SPDX-License-Identifier: Apache-2.0
"""Compile Kimi-K3.1's wide launches while the weights load.

The wide launch compiles one build for each bucket and layer variant: about 900
builds per rank at 6 draft tokens and 60 requests, an hour serially. A build is
decided by its builder's arguments (``wide.plan_jobs``). Those come from the model's
structure, its configuration and the weight formats, not from weight values.

1. The first checkpoint tensor the loader hands SGLang (``MonoSpec.load_tensor``) starts a pool of
   worker processes (``common.prebuild``) and submits the builds predicted from the
   model as constructed (``predict``). Where SGLang's post-load processing decides a
   value, such as the merged MoE front weight's row offsets or the in-proj format,
   ``predict`` repeats that decision from the module's configuration.
2. After the load, ``Wide.warmup`` plans the exact builds (``ExactBuilds``). A build
   that was predicted is found by name, already compiled or in flight. A
   build that was not predicted joins the queue, and queued predictions that the
   exact plan does not need are dropped. Each bucket's objects are loaded into its
   launchers before warmup launches them.

A wrong prediction costs only worker time: the serving process launches only the
builds it planned itself.
"""

from __future__ import annotations

import logging
import sys
import time
from types import SimpleNamespace

from sgl_amd_mono.common import prebuild as pb
from sgl_amd_mono.kimi_k31 import wide

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them): the
# prediction repeats SGLang's post-load decisions from the model as constructed.
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
    "srt/kernel_plugins/amd/binding.py": ("_server_step", "_capture_keys"),
    "srt/models/kimi_k3.py": (
        "_merge_front_weights",
        "_may_fuse_kda_inproj",
        "set_dspark_layers_to_capture",
        # read off the module (sys.modules) by the front prediction
        "get_platform",
        "_is_hip",
        "_is_gfx95",
        "use_aiter",
        "envs",
        "k3_ar_fusion",
    ),
    "srt/environ.py": ("SGLANG_K3_SHARDED_MOE", "SGLANG_K3_AR_FUSION"),
    "srt/layers/communication/k3_ar_fusion.py": ("enabled",),
    "srt/model_executor/model_runner.py": ("spec_aux_config",),
}
# below this share of the exact plan predicted, the prediction has drifted from
# SGLang's post-load decisions it repeats (_front_rows, _eligible, _in_proj_fmt)
HIT_RATE_WARN = 0.9

_STATE = dict(predicted=frozenset(), started=None, error=None, t_first_tensor=None)


def _say(msg):
    pb._say(f"k31: {msg}")


def _tp_size() -> int:
    try:
        from sglang.srt.runtime_context import get_parallel

        return max(1, int(get_parallel().tp_size))
    except Exception:  # noqa: BLE001
        return 8


# ---------------------------------------------------------------- hook from the loader
def on_load_tensor(copies, model, name, tensor) -> None:
    """``MonoSpec.load_tensor``: the first tensor starts the prediction."""
    if _STATE["t_first_tensor"] is not None:
        return
    _STATE["t_first_tensor"] = time.time()
    try:
        start(model)
    except Exception as e:  # noqa: BLE001 - never fail the load over a prediction
        _STATE["error"] = f"{type(e).__name__}: {e}"
        logger.warning(
            "mono prebuild: prediction failed: %s", _STATE["error"], exc_info=True
        )
        _say(f"prediction failed: {_STATE['error']}")


def start(model) -> None:
    if not pb.enabled() or pb.has_shared_pool():
        return
    from sgl_amd_mono.kimi_k3 import spec as k3

    if not (k3.WIDE and k3._wide_will_run()):
        return
    L = wide.tokens()
    if L not in wide.SUPPORTED_L:
        return
    t0 = time.time()
    jobs = predict(model, L)
    from sglang.srt.runtime_context import get_parallel

    pool = pb.shared_pool(_tp_size(), tag=f"r{get_parallel().tp_rank}")
    if pool is None:
        return
    names = [pool.submit(builder, kw) for _, _, _, builder, kw in jobs]
    _STATE.update(predicted=frozenset(names), started=time.time())
    _say(
        f"predicted {len(set(names))} builds ({len(jobs)} launches) in "
        f"{time.time() - t0:.1f} s; {pool.n_workers} workers a rank, objects in {pool.dir}"
    )


# ---------------------------------------------------------------- DSpark captures
def _runner_captures(bb):
    """The layers DSpark captures: ``bb.dspark_layers_to_capture`` once set, else what
    the ModelRunner that is loading this model will set it to after the load
    (``spec_aux_config.dflash_target_layer_ids``; the model runner sets it only
    after the monokernel build, and the first served step would compile the
    capture variants inside the graph capture). Found on the caller's stack: both
    the load and the build run inside ``ModelRunner.load_model``."""
    ids = getattr(bb, "dspark_layers_to_capture", None)
    if ids:
        return set(ids)
    f = sys._getframe(1)
    while f is not None:
        cfg = getattr(f.f_locals.get("self"), "spec_aux_config", None)
        if cfg is not None:
            if getattr(cfg, "dflash_use_aux_hidden_state", False) and getattr(
                cfg, "is_dspark", False
            ):
                return set(cfg.dflash_target_layer_ids or ())
            return set()
        f = f.f_back
    return set()


# ---------------------------------------------------------------- prediction
def _kk():
    return sys.modules["sglang.srt.models.kimi_k3"]


def _front_merged(mlp) -> bool:
    """Whether ``KimiK3MoE._merge_front_weights`` will merge the three-way front
    (shared gate_up, router gate, latent down) after the load."""
    kk = _kk()
    if not getattr(mlp, "use_latent_moe", False):
        return False
    if not (kk.get_platform().is_cuda or kk.get_platform().is_hip):
        return False
    if mlp.shared_experts is None or not mlp.moe_a2a_backend.is_none():
        return False
    mods = [mlp.shared_experts.gate_up_proj, mlp.gate, mlp.routed_expert_down_proj]
    if any(getattr(m, "weight", None) is None for m in mods):
        return False
    dtypes = {m.weight.dtype for m in mods}
    import torch

    return len(dtypes) == 1 and dtypes.pop() in (torch.bfloat16, torch.float16)


def _eligible(mlp) -> bool:
    """``KimiK3MoE._eligible_for_fused_front`` after the load."""
    import torch

    return _front_merged(mlp) and mlp.shared_experts.down_proj.weight.dtype in (
        torch.bfloat16,
        torch.float16,
    )


def _front_rows(mlp, rank, tp):
    """``wide._front_weight``'s rows after the merge (and the sharded front's lead copy)."""
    import torch

    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf

    if not _eligible(mlp) or mlp.gate.weight.dtype != torch.bfloat16:
        return None
    kk = _kk()
    gu = mlp.shared_experts.gate_up_proj.weight.shape[0]
    n_e = mlp.gate.weight.shape[0]
    n_l = mlp.routed_expert_down_proj.weight.shape[0]
    fp32 = not kk._is_hip or (kk._is_gfx95 and kk.use_aiter())
    lead = 0
    # k3_ar_fusion.enabled() is a collective setup the first time it runs on the GPUs
    # that have the fusion; it is off on ROCm unless SGLANG_K3_AR_FUSION is set,
    # whose outcome this does not repeat
    if kk.envs.SGLANG_K3_AR_FUSION.is_set():
        raise ValueError(
            "SGLANG_K3_AR_FUSION is set: the sharded front is not predicted"
        )
    ar_fusion = not kk._is_hip and kk.k3_ar_fusion.enabled()
    if kk.envs.SGLANG_K3_SHARDED_MOE.get() and fp32 and tp > 1 and ar_fusion:
        rows, rem = divmod(n_e + n_l, tp)
        if not rem and rows % 4 == 0:
            lead = rows
    return (lead + gu + rank * mf.E_R, lead + gu + n_e + rank * mf.L_R, lead)


def _in_proj_fmt(attn):
    """``k1._in_proj_operands``' format and split after the load, or None."""
    import torch

    from sgl_amd_mono.kimi_k3.gfx950.attention import kda

    if getattr(attn, "_qkvgbfa_in_qkvg_proj", False):
        return None  # merged Quark FP8: shuffled or not is decided at load
    w = attn.fused_qkvg_proj.weight
    if w.dtype == torch.bfloat16 and attn._may_fuse_kda_inproj():
        return kda.W_BF16, False
    return None


def _o_fmt(o_proj):
    import torch

    from sgl_amd_mono.kimi_k3 import CORE, HF_CONFIG
    from sgl_amd_mono.kimi_k3.gfx950.stages import oproj

    w = getattr(o_proj, "weight", None)
    if (
        w is not None
        and o_proj.bias is None
        and w.dtype == torch.bfloat16
        and tuple(w.shape) == (HF_CONFIG["hidden_size"], CORE)
    ):
        return oproj.O_BF16
    return None


def _kda_desc(bb, i, rank, tp, tails):
    layer = bb.layers[i]
    attn, moe = layer.self_attn, layer.mlp
    ip = _in_proj_fmt(attn)
    o_fmt = _o_fmt(attn.o_proj)
    if ip is None or o_fmt is None:
        return None
    t1 = (i - 1) in tails
    up_norm = False
    if t1:
        prev = bb.layers[i - 1].mlp
        up_norm = prev.routed_expert_up_proj.weight[
            rank * wide.SL : (rank + 1) * wide.SL
        ].is_contiguous()
    return SimpleNamespace(
        i=i,
        t1=t1,
        write=bool(layer.is_block_write_layer),
        nvb=layer.prev_valid_blocks,
        ip_fmt=ip[0],
        ip_split=ip[1],
        o_fmt=o_fmt,
        front_rows=_front_rows(moe, rank, tp),
        up_norm=up_norm,
        eps=layer.input_layernorm.variance_epsilon,
        onorm_eps=float(attn.o_norm.eps),
    )


def _dsa_desc(bb, i, rank, tp):
    layer = bb.layers[i]
    o_fmt = _o_fmt(layer.self_attn.o_proj)
    if o_fmt is None:
        return None
    return SimpleNamespace(
        i=i,
        nvb=layer.prev_valid_blocks,
        eps=layer.post_attention_layernorm.variance_epsilon,
        o_fmt=o_fmt,
        front_rows=_front_rows(layer.mlp, rank, tp),
    )


def _buckets(L):
    """``Wide``'s buckets as ``kimi_k3.spec._build`` sizes them from the routed widths."""
    try:
        from sglang.srt.kernel_plugins.amd.binding import _capture_keys, _server_step

        from sgl_amd_mono.kimi_k31.spec import SPEC

        mode, tokens = _server_step()
        keys = _capture_keys(mode=mode, tokens=tokens)
        rows = {k.rows for k in keys}
        widths = tuple(
            w
            for w in SPEC.widths("gfx950")
            if w % tokens == 0 and (not keys or w in rows)
        )
        mine = set(wide.widths_at(L))
        served = [w for w in widths if w in mine]
        if served:
            return wide.buckets(L=L, max_rows=max(served))
    except Exception as e:  # noqa: BLE001
        _say(f"buckets: every bucket ({type(e).__name__}: {e})")
    return wide.buckets(L=L)


def predict(model, L) -> list:
    """The builds ``Wide.warmup`` will ask for, from the model before its weights load."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod

    p = get_parallel()
    rank, tp = p.tp_rank, p.tp_size
    lm = getattr(model, "language_model", model)
    bb = lm.model
    idx = [
        i for i in range(bb.start_layer, bb.end_layer) if wide._is_covered(bb.layers[i])
    ]
    cov = set(idx)
    entry = {
        i - 1
        for i in idx
        if (i - 1) not in cov
        and i - 1 >= bb.start_layer
        and wide._tail_fusable(bb.layers[i - 1], _eligible)
    }
    dsa_idx = [
        i
        for i in range(bb.start_layer, bb.end_layer)
        if i not in cov and wide._dsa_fusable(bb.layers[i], _eligible)
    ]
    kda, dsa, why = {}, {}, set()
    for i in idx:
        try:
            d = _kda_desc(bb, i, rank, tp, cov | entry)
        except Exception as e:  # noqa: BLE001 - this layer is left to the exact plan
            d, _ = None, why.add(f"{type(e).__name__}: {e}")
        if d is not None:
            kda[i] = d
    for i in dsa_idx:
        try:
            d = _dsa_desc(bb, i, rank, tp)
        except Exception as e:  # noqa: BLE001
            d, _ = None, why.add(f"{type(e).__name__}: {e}")
        if d is not None:
            dsa[i] = d
    if why:
        _say(f"unpredicted layers: {sorted(why)[:3]}")
    if len(kda) != len(idx) or len(dsa) != len(dsa_idx):
        # a launch's build depends on the count of its kind's layers: a partial set
        # predicts no build of that kind right
        _say(
            f"predicted {len(kda)} of {len(idx)} KDA layers, {len(dsa)} of "
            f"{len(dsa_idx)} DSA layers (the others' formats are decided at load); "
            "predicting only the kinds with every layer"
        )
        kda = kda if len(kda) == len(idx) else {}
        dsa = dsa if len(dsa) == len(dsa_idx) else {}
    state_bf16, _ = k1_mod._state_config()
    ring = k1_mod._ring_mode()
    captures = _runner_captures(bb)
    buckets = _buckets(L)
    _say(
        f"predicting {len(idx)} KDA layers, {len(dsa_idx)} DSA layers, {L} tokens a "
        f"request, captures {sorted(captures)}, buckets {buckets}"
    )
    return wide.plan_jobs(
        L=L,
        buckets=buckets,
        kda=kda,
        dsa=dsa,
        entry=entry,
        start=bb.start_layer,
        end=bb.end_layer,
        captures=captures,
        capture_stream=wide._capture_stream(bb) if captures else "attn_res",
        state_bf16=state_bf16,
        ring=ring,
    )


# ---------------------------------------------------------------- after the load
class ExactBuilds:
    """The exact plan's builds: submitted to the pool (the predicted one, or a new
    one), and attached bucket by bucket."""

    def __init__(self, w, jobs, pool):
        self.t0 = time.time()
        self.wide = w
        predicted = _STATE["predicted"]
        self.pool = pool
        self.by_bucket: dict = {}
        names = []
        for b, kind, idx, builder, kw in jobs:
            name = pool.submit(builder, kw)
            names.append(name)
            self.by_bucket.setdefault(b, []).append((kind, idx, builder, kw, name))
        dropped = pool.keep_only(names)
        pool.prioritize(names)
        uniq = set(names)
        hit = uniq & predicted
        st = pool.stats()
        self.n_attached = self.n_failed = self.n_warmed = 0
        self.wait_s = 0.0
        t_first = _STATE["t_first_tensor"]
        _say(
            f"exact plan: {len(uniq)} builds ({len(jobs)} launches); predicted "
            f"{len(hit)} of them ({len(predicted)} predicted, {dropped} dropped unbuilt); "
            f"{st['done']} built before the load ended"
            + (
                f" ({self.t0 - t_first:.0f} s after the first tensor)"
                if t_first is not None
                else ""
            )
            + f"; {st['workers']} workers"
        )
        if predicted and len(hit) < HIT_RATE_WARN * len(uniq):
            logger.warning(
                "mono prebuild: the prediction made %d of the %d builds the exact plan "
                "needs; kimi_k31.prebuild's copy of SGLang's post-load decisions has "
                "drifted (the rest compile after the load)",
                len(hit),
                len(uniq),
            )

    def attach_bucket(self, b) -> None:
        """Wait for bucket b's objects and load them; a collective (the ranks agree on
        which launchers compile in place)."""
        entries = self.by_bucket.get(b, [])
        t = time.time()
        # one deadline for the whole plan: what is not built by then compiles here
        left = max(0.0, self.t0 + pb.wait_timeout() - time.time())
        res = self.pool.wait([e[4] for e in entries], timeout=left)
        self.wait_s += time.time() - t
        st = pb.load_agreed(
            self.wide.group,
            [(builder, kw, name) for _, _, builder, kw, name in entries],
            res,
        )
        self.n_attached += st["attached"]
        self.n_failed += st["failed"]
        self.n_warmed += st["warmed"]

    def finish(self) -> None:
        st = self.pool.stats()
        rs = [r for r in self.pool.results_snapshot() if "done_at" in r]
        t_first = _STATE["t_first_tensor"]
        busy = sum(
            r.get("compile_s", 0) + r.get("build_s", 0) + r.get("export_s", 0)
            for r in rs
        )
        before = sum(1 for r in rs if r["done_at"] <= self.t0)
        last = max((r["done_at"] for r in rs), default=self.t0)
        pb.close_shared_pool()
        _say(
            f"done: {self.n_attached} launchers loaded, {self.n_warmed} in FlyDSL's cache, "
            f"{self.n_failed} compiled here; "
            f"{st['done']} objects built ({before} before the load ended), "
            f"{busy:.0f} worker-s; last built {last - self.t0:.0f} s after the load, "
            f"warmup waited {self.wait_s:.0f} s for objects"
            + (
                f"; pool started {(_STATE['started'] or self.t0) - t_first:.0f} s after the first tensor"
                if t_first
                else ""
            )
        )
