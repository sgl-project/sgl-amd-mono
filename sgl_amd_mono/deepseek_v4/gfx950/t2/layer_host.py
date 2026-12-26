# SPDX-License-Identifier: Apache-2.0
"""The span hosts of two requests a step (14 rows) for the glue (``layer_launch.host_build``):

- ``pre``: boundary A, front A / B and the compressor in one launch, assembled by the template's own copy of the
  span assembler from the pre groups registered here (``span_host.SpanHost``, as t1's). The groups are bound by
  this template's own binders (``binders.py``): t1 names its groups alike, and ``span_host.BINDERS`` holds t1's;
- ``post``: wo_a, wo_b with the attention's TP8 sum and boundary B, then the router, the experts and their TP8
  sum, in one launch written by hand (``post_launch.py``), behind the glue's host protocol (``PostHost``).

A preset's kernels share one runtime (a family: the epoch buffer, the scratch, the peer buffer). The glue's order
holds (``layer_launch.build``): every key built, then attached (collective: the epoch's broadcast, the peer
buffer's exchange), then compiled, before any launch.

The template builds no launch of the model's first layer (its boundary A is hc_pre alone), none with the next
layer's pre and no timeline build: NotImplementedError, and the glue keeps SGLang's own forward for those layers
(a layer is served with both its launches or not at all). Nothing here imports ``t1/``.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import torch

from sgl_amd_mono.deepseek_v4 import compiled, span_host

from . import binders

ROWS = 14  # two requests x 7
TP = 8  # the ranks the template's launches are built for
H = 7168
HC = 4
PICKS = (
    7  # 6 routed experts and the fused shared one: the route's ids / weights columns
)
# the attention back end's weights as SGLang loads them on a TP8 rank: (name, shape, bytes an element)
BACK = {
    "woa": ("self_attn.wo_a.weight", (2048, 4096), 1),
    "woa_s": ("self_attn.wo_a.weight_scale_inv", (2, 8, 32), 1),
    "wob": ("self_attn.wo_b.weight", (H, 2048), 1),
    "wob_s": ("self_attn.wo_b.weight_scale_inv", (56, 16), 4),
}
BF16, F32 = torch.bfloat16, torch.float32
RUNTIMES: dict = {}  # device -> the post family's runtime
KERNELS: dict = {}  # (routed by the token id, the gate's bias in bf16, the TP size) -> the post launch
COMPILED: dict = {}  # id(launch) -> launch

# what this template does not build (the glue's table, ``layer_launch.NO_FIRST_LAYER`` / ``NO_NEXT_PRE``, says the
# same): no launch of the model's first layer; and no ``NEXT_PRE``: no post launch with the next layer's pre
FIRST_LAYER = False
# the group modules: each ``register()``s its groups (span_plan.register) and its binders (binders.register_binder)
GROUP_MODULES = ("pre_boundary", "pre_front", "pre_compressor")
_REGISTERED: list = []


def build(key):
    rows = int(key.batch) * int(key.tokens)
    if rows != ROWS:
        raise NotImplementedError(f"the t2 template builds {ROWS} rows, not {rows}")
    if int(key.tp) != TP:
        raise NotImplementedError(
            f"the t2 template builds its launches for TP{TP}, not TP{int(key.tp)}"
        )
    if getattr(key, "next_pre", False):
        raise NotImplementedError(
            "the t2 template has no post launch with the next layer's pre"
        )
    if key.timeline:
        raise NotImplementedError("the t2 template has no timeline build")
    if key.preset == "post":
        return PostHost(key)
    if key.preset != "pre":
        raise NotImplementedError(f"the t2 template has no {key.preset} launch")
    if key.first:
        raise NotImplementedError(
            "the t2 template has no pre launch of the model's first layer"
        )
    layer, LA, LR = span_host.assembler_of(__package__)
    span_host.register_groups(__package__, GROUP_MODULES, _REGISTERED)
    fits = span_host.group_fits(__package__, _REGISTERED)
    return span_host.SpanHost(
        key,
        build_span=span_host.fitted(layer, LA, fits),
        LA=LA,
        LR=LR,
        binders=binders.BINDERS,
    )


def _need(cond, what):
    if not cond:
        raise ValueError(f"t2 post: {what}")


def _get(state, name):
    t = state.get(name)
    _need(isinstance(t, torch.Tensor), f"{name} is not in the layer's state")
    return t


def _runtime(device, rank, tp, group, deadline_s):
    """The post family's runtime on this rank (collective: the epoch's broadcast, the peer buffer's exchange)."""
    import torch.distributed as dist

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.common.peer import PeerBuffer

    from . import fault, post_launch

    dev = torch.device(device)
    epoch = torch.zeros(128, dtype=torch.int32, device=dev)
    e0 = [random.randrange(1 << 20, 1 << 28) * 2 if rank == 0 else 0]
    if tp > 1 and group is not None:
        dist.broadcast_object_list(e0, src=dist.get_global_rank(group, 0), group=group)
    epoch[0] = e0[0]
    fault.arm(epoch, e0[0])
    ticks = guard.deadline_ticks(deadline_s)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
    plan = post_launch.plan()
    half = plan["peer"]["half"]
    peer = PeerBuffer(2 * half + guard.FLAG_BYTES, group, rank, tp, dev)
    peer.bytes[: 2 * half].fill_(
        255
    )  # both regions (the boundary's and the FFN sum's) start SENT
    peer.bytes[2 * half :].zero_()
    torch.cuda.synchronize(dev)
    if tp > 1 and group is not None:
        dist.barrier(group=group)  # no rank pushes before every rank armed its regions
    scratch = torch.zeros(plan["scratch_bytes"], dtype=torch.uint8, device=dev)
    return SimpleNamespace(
        epoch=epoch,
        scratch=scratch,
        sym=peer.local,
        peers=peer.addresses.data_ptr(),
        rank=rank,
        peer=peer,
    )


class PostHost:
    """One SpanKey's post launch at two requests: the glue's host protocol (as ``span_host.SpanHost``'s)."""

    def __init__(self, key):
        from . import fault, post_launch

        self.key = key
        self.hashed = bool(key.hash_route)
        # a layer routed by its gate has the score bias in bf16 as SGLang loads it; a layer routed by the token id
        # has none (prepare refuses a layer that does not match)
        self.bias_bf16 = not self.hashed
        tp = int(key.tp)  # build() lets TP 8 alone through
        k = (self.hashed, self.bias_bf16, tp)
        if k not in KERNELS:
            # compiled once: every layer of a step calls it (a plain FlyDSL call is traced again every time)
            KERNELS[k] = compiled.Launch(
                post_launch.build_post2(self.hashed, self.bias_bf16, tp)[0]
            )
        self.launch = KERNELS[k]
        name = post_launch.kernel_name(self.hashed, self.bias_bf16)
        # ``sites``: a fault-injection build's guard sites by their owners (the fail-stop test names its wait)
        self.built = SimpleNamespace(name=name, sites=fault.sites(name))
        self.family = (key.span, key.batch, False)
        self.rt = None

    def attach(self, *, tp_rank, tp_size, group, device, deadline_s):
        k = str(device)
        if k not in RUNTIMES:
            RUNTIMES[k] = _runtime(device, tp_rank, tp_size, group, deadline_s)
        self.rt = RUNTIMES[k]

    def compile(self):
        """The launch compiled without running it (once a kernel), before any rank's first launch."""
        if id(self.launch) in COMPILED:
            return
        from sgl_amd_mono.common.precompile import compile_only

        compile_only(self.launch)
        COMPILED[id(self.launch)] = self.launch

    def prepare(self, state, meta):
        """The layer's tensors, read in place, and the launch's outputs. A tensor the launch reads in another
        precision is a copy made here (``held`` keeps it; the glue registers it with the build)."""
        t = {"gate_w": _get(state, "mlp.gate.weight")}
        if self.hashed:
            tid = _get(state, "mlp.topk.tid2eid")
            _need(
                tid.dtype == torch.int32,
                f"topk.tid2eid {tid.dtype}: the launch reads int32",
            )
            t["tid"] = tid
        else:
            bias = _get(state, "mlp.gate.e_score_correction_bias")
            _need(
                bias.dtype == BF16,
                f"gate.e_score_correction_bias {bias.dtype}: the launch reads bf16",
            )
            t["bias"] = bias
        for k, name in (
            ("w13", "w13_weight"),
            ("w13s", "w13_weight_scale_inv"),
            ("w2", "w2_weight"),
            ("w2s", "w2_weight_scale_inv"),
        ):
            t[k] = _get(state, f"mlp.experts.{name}")
        for k, (name, shape, isz) in BACK.items():
            w = _get(state, name)
            _need(
                tuple(w.shape) == shape and w.element_size() == isz,
                f"{name} {tuple(w.shape)} {w.dtype}, want {shape} x {isz} B",
            )
            t[k] = w
        _need(t["wob_s"].dtype == F32, f"wo_b scale {t['wob_s'].dtype}, want float32")
        fn = _get(state, "hc_ffn_fn")
        _need(
            fn.dtype == F32 and tuple(fn.shape) == (HC * (HC + 2), HC * H),
            f"hc_ffn_fn {fn.dtype} {tuple(fn.shape)}",
        )
        nw = _get(state, "post_attention_layernorm.weight")
        t.update(
            hc_fn=fn,
            hc_scale=_get(state, "hc_ffn_scale").float(),
            hc_base=_get(state, "hc_ffn_base").float(),
            norm_w=nw if nw.dtype == BF16 else nw.to(BF16),
        )
        for name, w in t.items():
            _need(w.is_contiguous(), f"{name} is not contiguous")
        dev = t["gate_w"].device
        outs = {
            "ffn_out": torch.empty(ROWS, H, dtype=BF16, device=dev),
            "route.ids": torch.zeros(ROWS, PICKS, dtype=torch.int32, device=dev),
            "route.weights": torch.zeros(ROWS, PICKS, dtype=F32, device=dev),
            "B.residual": torch.empty(ROWS, HC, H, dtype=BF16, device=dev),
            "B.x": torch.empty(ROWS, H, dtype=BF16, device=dev),
            "B.post": torch.empty(ROWS, HC, dtype=F32, device=dev),
            "B.comb": torch.empty(ROWS, HC, HC, dtype=F32, device=dev),
        }
        static = {name: w.data_ptr() for name, w in t.items()}
        static.update({name: o.data_ptr() for name, o in outs.items()})
        return span_host.Handle(static=static, outs=outs, held=list(t.values()))

    def bad(self) -> str | None:
        return span_host.BAD.get(self.family)

    def run(self, preset, handle, ins, pools):
        if self.rt is None:
            raise RuntimeError(f"{self.built.name}: run before attach")
        why = self.bad()
        if why is not None:
            raise RuntimeError(f"{self.built.name}: the family is off ({why})")
        rt, a = self.rt, handle.static
        ids = ins.get("in.input_ids")
        _need(
            isinstance(ids, torch.Tensor)
            and ids.dtype == torch.int64
            and ids.numel() == ROWS,
            f"the rows' token ids {None if ids is None else (tuple(ids.shape), ids.dtype)}",
        )
        xq, xs = ins.get("xq"), ins.get("xs")
        _need(
            isinstance(xq, torch.Tensor)
            and xq.element_size() == 1
            and xq.numel() == ROWS * 2 * 4096
            and xq.is_contiguous(),
            f"xq {None if xq is None else (tuple(xq.shape), xq.dtype)}",
        )
        _need(
            isinstance(xs, torch.Tensor)
            and xs.element_size() == 1
            and xs.numel() == ROWS * 2 * 32
            and xs.is_contiguous(),
            f"xs {None if xs is None else (tuple(xs.shape), xs.dtype)}",
        )
        r, p, c = ins.get("A.residual"), ins.get("A.post"), ins.get("A.comb")
        _need(
            isinstance(r, torch.Tensor)
            and tuple(r.shape) == (ROWS, HC, H)
            and r.dtype == BF16
            and r.is_contiguous(),
            "A.residual",
        )
        _need(
            isinstance(p, torch.Tensor)
            and p.numel() == ROWS * HC
            and p.dtype == F32
            and p.is_contiguous(),
            "A.post",
        )
        _need(
            isinstance(c, torch.Tensor)
            and c.numel() == ROWS * HC * HC
            and c.dtype == F32
            and c.is_contiguous(),
            "A.comb",
        )
        stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        self.launch(
            rt.epoch.data_ptr(), rt.scratch.data_ptr(), rt.sym, rt.peers, rt.rank,
            xq.data_ptr(), xs.data_ptr(), a["woa"], a["woa_s"], a["wob"], a["wob_s"],
            r.data_ptr(), p.data_ptr(), c.data_ptr(), a["hc_fn"], a["hc_scale"], a["hc_base"], a["norm_w"],
            a["B.residual"], a["B.x"], a["B.post"], a["B.comb"],
            a["gate_w"], a.get("bias", 0), a.get("tid", 0), ids.data_ptr(), a["route.ids"], a["route.weights"],
            a["w13"], a["w13s"], a["w2"], a["w2s"], a["ffn_out"],
            stream=stream,
        )  # fmt: skip
        return dict(handle.outs)

    def errors(self) -> list[str]:
        """The family's guard error words that are set, described (it reads the device)."""
        if self.rt is None:
            return []
        return span_host.describe_errors([int(v) for v in self.rt.epoch[3:6].tolist()])

    def verify(self, group) -> list[str]:
        """The family's launch counts and error words on every rank (collective); a failure turns the family
        off on every rank (span_host.check_family)."""
        if self.rt is None:
            return []
        return span_host.check_family(
            self.family, "t2 post", self.rt.epoch, self.errors, group
        )


def reset() -> None:
    """Forget the runtimes and kernels of this process (tests)."""
    RUNTIMES.clear()
    KERNELS.clear()
    COMPILED.clear()
