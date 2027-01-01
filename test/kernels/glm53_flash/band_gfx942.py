# SPDX-License-Identifier: Apache-2.0
"""``check_layer_gfx942.py --check-band``: the gfx942 launch's divisions next to the
overflow of the f32 exp, against SGLang's own functions.

1 + exp(-x) is finite and above 2^126 for -88.72 < x < -87.34, the bf16 values -88.5,
-88 and -87.5 (``BAND``): the reciprocal of such a divisor is below the smallest normal
f32 and the reciprocal instruction returns 0 for it. The launch divides by a divisor
above 2^126 after scaling it (``kernel.py``, ``div``). The check puts a pre-activation
of every use of that division at the three values, and beside them at -87, where the
reciprocal is a normal number, and at -89, where the divisor is +inf (``NEAR``), and
compares what the launch makes of them, bit for bit, with what SGLang's functions make
of the launch's own inputs (read back from its mailboxes):

- the KDA convolution's SiLU, x / (1 + exp(-x)): ``causal_conv1d_update``;
- the KDA beta gate, 1 / (1 + exp(-x)): the recurrence of the step's form (decode:
  ``TritonKDAKernel.decode``; verify: the fused chain-verify kernel, and the unfused
  pair it replaces: SGLang's paths must agree with each other as well);
- the KDA output gate: ``FusedRMSNormGated`` on SGLang's own read-outs;
- the mHC post gate of the attention sub-block: ``hc_pre``; of the FFN sub-block:
  the fused boundary a step of at most 16 rows takes (``apply_mhc_post_pre_boundary``,
  the attention's post with the FFN's pre), and ``hc_pre``, which must agree with it.

Neither the SiLU nor beta leaves the launch as such; both are read from the recurrent
state it writes after the first row of the first request, on heads whose arithmetic
has one rounding (``band_state``, ``band_weights``). A probe head's conv weights take
the oldest tap alone, so a channel's pre-activation is that tap of the committed conv
state; its committed recurrent state is 0 and its values are 32 (a SiLU of 32 is 32),
so the state after the row is, in column c of every row, (beta x 32) x (k_c x s), s
the head's key scale:

- head ``HEAD_SILU``: keys at ``POINTS`` and one at 2^-100 (its SiLU is 2^-101: it
  gives s, the scale of a key whose squares are all 0), beta pre-activation 0 (0.5);
- heads ``HEAD_BETA`` ..: one key of 1024, the beta pre-activation at a point each;
- head ``HEAD_GATE``: one key and one query of 1024, beta 0.5: the scale the beta heads
  share, and 128 equal read-outs whose output gate pre-activations are the points.

A pre-activation that has no bias after its projection (beta, the output gate) is
put at a point by a weight row with one element: the launch is run once to read the
normed input's element (``steering``), then with the row that makes the point.

``--check-kda-step`` (``kda_step``) takes the same functions on weights and a state
as drawn, where the launch and SGLang round apart in the order of a sum and in the
last place of an exp or of a reciprocal square root: every row of the head outputs
of the launch's KDA step within a bound of SGLang's whole step, and the state the
step writes within the spec's bounds for it."""

import math
import os

import torch

from sgl_amd_mono.glm53_flash.gfx942.config import (
    EPS,
    HC_EPS,
    HC_MULT,
    HC_POST_MULT,
    HIDDEN,
    KDA_DIM,
    KDA_HEADS,
    KDA_LOWER_BOUND,
    KDA_PROJ,
    O_NORM_EPS,
    SINKHORN_ITERS,
)

BAND = (-88.5, -88.0, -87.5)
NEAR = (-87.0, -89.0)
POINTS = BAND + NEAR
HEAD_SILU = 0
HEAD_BETA = 1
HEAD_GATE = HEAD_BETA + len(POINTS)
PROBE_HEADS = tuple(range(HEAD_GATE + 1))
# a probe head's values, its one large key (and query) and the key that gives the scale
# of an all-tiny key: SiLU(32) = 32 and SiLU(1024) = 1024 (1 + exp(-x) is 1), SiLU(2^-100)
# = 2^-101 (1 + exp(-x) is 2); 1024^2 + 1e-6 is 2^20 in f32
V_VALUE = 32.0
K_BIG = 1024.0
K_TINY = 2.0**-100
TINY_COL = len(POINTS)
# beta x value of a head whose beta pre-activation is 0
HALF_V = 0.5 * V_VALUE


def beta_col(h: int, heads: int) -> int:
    """The input column the first run's beta row of head ``h`` reads."""
    return h * (HIDDEN // heads)


def band_state(state, tp: int) -> None:
    """Make ``state`` (a ``FlashKdaState`` as the check draws it) the probe heads'
    committed state, in every slot, in place: recurrent state 0; of the conv state's
    oldest tap the values 32, the queries 0 and the keys as the module says."""
    P, KD = KDA_PROJ // tp, KDA_DIM
    conv, rec = state.conv_state, state.rec_state
    for h in PROBE_HEADS:
        rec[:, h] = 0
        for seg in range(2):  # q | k
            conv[:, 0, seg * P + h * KD : seg * P + (h + 1) * KD] = 0
        conv[:, 0, 2 * P + h * KD : 2 * P + (h + 1) * KD] = V_VALUE
    k = P + HEAD_SILU * KD
    conv[:, 0, k : k + len(POINTS)] = torch.tensor(
        POINTS, dtype=conv.dtype, device=conv.device
    )
    conv[:, 0, k + TINY_COL] = K_TINY
    for h in range(HEAD_BETA, HEAD_GATE + 1):
        conv[:, 0, P + h * KD] = K_BIG
    conv[:, 0, HEAD_GATE * KD] = K_BIG


def band_weights(ffn, attn, tp: int, beta=None, gate=None):
    """The probe weights, from a layer's random ones: (FFN weights, attention
    weights). Both mHC post gates read their bias alone (the mix rows 0), the biases
    at ``POINTS``; the probe heads' conv weights take the oldest tap alone; the output
    norm's weight is rounded to bf16 (SGLang holds it in the model's dtype).
    ``beta`` None: the first run, every head's beta row reads one input column
    (``beta_col``). Else ``beta`` [(column, weight)] a head of ``HEAD_BETA`` .. and
    ``gate`` [(column, weight)] a channel of ``HEAD_GATE``'s output gate: rows of one
    element (``steering``); the beta rows of ``HEAD_SILU`` and ``HEAD_GATE`` are 0."""
    from msgspec.structs import replace

    P, H, KD = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
    conv_w = attn.conv_w.clone()
    for h in PROBE_HEADS:
        for seg in range(3):
            rows = slice(seg * P + h * KD, seg * P + (h + 1) * KD)
            conv_w[rows] = 0
            conv_w[rows, 0] = 1
    w_in, w_gb = attn.w_in.clone(), attn.w_gb.clone()
    if beta is None:
        for h in range(H):
            w_in[3 * P + h] = 0
            w_in[3 * P + h, beta_col(h, H)] = 1
    else:
        w_in[3 * P + HEAD_SILU] = 0
        w_in[3 * P + HEAD_GATE] = 0
        for i, (col, w) in enumerate(beta):
            w_in[3 * P + HEAD_BETA + i] = 0
            w_in[3 * P + HEAD_BETA + i, col] = w
        for e, (col, w) in enumerate(gate):
            w_gb[HEAD_GATE * KD + e] = 0
            w_gb[HEAD_GATE * KD + e, col] = w

    def post(w):
        fn, base = w.hc_fn.clone(), w.hc_base.clone()
        fn[HC_MULT : 2 * HC_MULT] = 0
        base[HC_MULT : 2 * HC_MULT] = torch.tensor(
            [POINTS[i % len(POINTS)] for i in range(HC_MULT)],
            dtype=base.dtype,
            device=base.device,
        )
        return replace(w, hc_fn=fn, hc_base=base)

    attn = replace(
        post(attn),
        conv_w=conv_w,
        w_in=w_in,
        w_gb=w_gb,
        w_on=attn.w_on.bfloat16().to(attn.w_on.dtype),
    )
    return post(ffn), attn


def steer_to(target: float, x: float):
    """A bf16 weight w with bf16(w x x) == ``target`` for the bf16 value ``x`` (the
    product of two bf16 values is exact in f32): the bf16 value nearest to target / x
    or a neighbour of it; None when none of the three makes it."""
    if x == 0.0 or not math.isfinite(x):
        return None
    t = torch.tensor(target, dtype=torch.float32)
    xs = torch.tensor(x, dtype=torch.float32)
    near = (t / xs).bfloat16().view(torch.int16)
    for step in (0, 1, -1):
        w = (near + step).view(torch.bfloat16)
        if bool((w.float() * xs).bfloat16().float() == t):
            return float(w)
    return None


def steering(proj0: torch.Tensor, tp: int):
    """The one-element rows of the second run, from the first run's projections of
    row 0 (``proj0`` [3P + H + 256]: q | k | v | beta | f_a | g_a, the beta rows
    reading ``beta_col``): ([(input column, weight)] a point for the beta heads,
    [(g_a column, weight)] a point for the output gate), each read where the input's
    magnitude is largest and a weight makes the point; None where no column does."""
    P, H, KD = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
    xs = proj0[3 * P : 3 * P + H].float().cpu()
    ga = proj0[3 * P + H + KD : 3 * P + H + 2 * KD].float().cpu()

    def pick(values, cols, target):
        for i in torch.argsort(values.abs(), descending=True).tolist():
            w = steer_to(target, float(values[i]))
            if w is not None:
                return cols[i], w
        return None

    beta = [pick(xs, [beta_col(h, H) for h in range(H)], t) for t in POINTS]
    gate = [pick(ga, list(range(KD)), t) for t in POINTS]
    return beta, gate


def sglang_refs(
    *, L, U, x, a, b, g2, conv0, rec0, idx, attn, ffn=None, streams=None
) -> dict:
    """What SGLang's own functions make of the launch's inputs, called as its KDA
    backend and its GLM-5.3-Flash layer call them on gfx942 (on the launch's device;
    the result on the CPU). ``x`` [n, 3P], ``b`` [n, H], ``a`` and ``g2`` [n, P]
    (bf16): the launch's projections of its n = U x L rows, pre-conv q | k | v, beta,
    decay gate and output gate inputs; ``conv0`` / ``rec0``: the committed state;
    ``idx`` [n] the rows' state slots; ``streams``: (x [n, HIDDEN], residual [n,
    HC_MULT, HIDDEN], post [n, HC_MULT], comb [n, HC_MULT, HC_MULT]) for the mHC
    functions (the post gates read their bias alone, so any finite ones do); None:
    the KDA step alone, no ``post`` in the result.

    ``silu`` [3P]: the conv's output of row 0; ``paths``: a path's read-outs [n, H,
    128] and its recurrent state after row 0 of request 0 [H, 128, 128] (decode: the
    conv and ``TritonKDAKernel.decode``; verify: the fused chain-verify kernel, and
    the conv with ``target_verify``); ``y`` [n, P]: the gated output norm of the
    served path's read-outs; ``writes``: the state the served path's step writes,
    by the name the spec's ``NUMERICS`` gives it (verify: the scratch rows of the
    step's U requests, ``inter_rec`` [U, L, H, 128, 128] and ``inter_conv`` [U, L, 3,
    3P]; decode: the requests' slots after the step, ``state`` [U, H, 128, 128] and
    ``conv`` [U, 3, 3P]); ``post``: the post gates [n, HC_MULT] of the attention
    mHC (``hc_pre``) and of the FFN mHC (the fused boundary); ``post_pre``: the FFN's
    from ``hc_pre``."""
    # SGLANG_USE_AITER is the recipe's variable (a server runs with it): with it
    # SGLang's mHC pre on gfx942 is AITER's. Set in the check's own process
    os.environ.setdefault("SGLANG_USE_AITER", "1")
    from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
    from sglang.kernels.ops.attention.linear.fused_kda_conv_recurrent_verify import (
        fused_kda_conv_gating_verify,
    )
    from sglang.kernels.ops.layernorm import mhc
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
    from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
        apply_mhc_post_pre_boundary,
    )

    n, KD = U * L, KDA_DIM
    P, H = x.shape[1] // 3, b.shape[1]
    dev = x.device
    req = idx[:n:L].contiguous()
    row = torch.arange(U, dtype=torch.int32, device=dev)
    kernel = TritonKDAKernel()
    gates = dict(A_log=attn.a_log, dt_bias=attn.dt_bias, lower_bound=KDA_LOWER_BOUND)

    def heads(qkv):
        return [
            t.unflatten(-1, (-1, KD)).unsqueeze(0) for t in qkv.split([P, P, P], -1)
        ]

    def scratch():
        return (
            torch.zeros(U + 1, L, 3, 3 * P, dtype=x.dtype, device=dev),
            torch.full((U + 1, L, H, KD, KD), float("nan"), device=dev),
        )

    paths = {}
    if L == 1:
        # SGLang's kernels take the conv state as a view of its rows with the taps
        # last, and write the rows through it
        rec, conv = rec0.clone(), conv0.clone()
        silu = causal_conv1d_update(
            x,
            conv.transpose(-1, -2),
            attn.conv_w,
            None,
            activation="silu",
            conv_state_indices=req,
        )
        q, k, v = heads(silu)
        o = kernel.decode(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b.unsqueeze(0),
            ssm_states=rec,
            cache_indices=req,
            query_start_loc=torch.arange(n + 1, dtype=torch.int32, device=dev),
            **gates,
        )
        paths["decode"] = (o, rec[int(req[0])])
        served = "decode"
        writes = {"state": rec[req.long()], "conv": conv[req.long()]}
    else:
        win, inter = scratch()
        o = fused_kda_conv_gating_verify(
            mixed_qkv=x,
            conv_weight=attn.conv_w,
            conv_bias=None,
            conv_state=conv0.clone().transpose(-1, -2),
            conv_state_indices=req,
            intermediate_conv_window=win.transpose(-1, -2),
            intermediate_state_indices=row,
            a=a.unsqueeze(0),
            b=b.unsqueeze(0),
            ssm_states=rec0.clone(),
            cache_indices=req,
            intermediate_states_buffer=inter,
            scale=KD**-0.5,
            T=L,
            num_q_heads=H,
            num_v_heads=H,
            head_k_dim=KD,
            head_v_dim=KD,
            **gates,
        )
        paths["fused verify"] = (o, inter[0, 0])
        writes = {"inter_rec": inter[:U], "inter_conv": win[:U]}
        win, inter = scratch()
        silu = causal_conv1d_update(
            x.view(U, L, 3 * P).transpose(1, 2),
            conv0.clone().transpose(-1, -2),
            attn.conv_w,
            None,
            activation="silu",
            conv_state_indices=req,
            intermediate_conv_window=win.transpose(-1, -2),
            intermediate_state_indices=row,
            retrieve_next_token=None,
            retrieve_next_sibling=None,
            retrieve_parent_token=None,
        )
        silu = silu.transpose(1, 2).reshape(n, 3 * P)
        q, k, v = heads(silu)
        o = kernel.target_verify(
            q=q,
            k=k,
            v=v,
            a=a.unsqueeze(0),
            b=b.unsqueeze(0),
            ssm_states=rec0.clone(),
            cache_indices=req,
            query_start_loc=torch.arange(0, n + 1, L, dtype=torch.int32, device=dev),
            intermediate_states_buffer=inter,
            intermediate_state_indices=row,
            cache_steps=L,
            retrieve_parent_token=None,
            **gates,
        )
        paths["unfused verify"] = (o, inter[0, 0])
        served = "fused verify"
    norm = FusedRMSNormGated(
        KD, eps=O_NORM_EPS, activation="sigmoid", device=dev, dtype=x.dtype
    )
    with torch.no_grad():
        norm.weight.copy_(attn.w_on)
        y = norm(paths[served][0].reshape(1, n, H, KD), g2.unflatten(-1, (-1, KD)))
    kda = dict(
        served=served,
        silu=silu[0].cpu(),
        paths={
            name: (o.reshape(n, H, KD).cpu(), st.cpu())
            for name, (o, st) in paths.items()
        },
        y=y.reshape(n, P).cpu(),
        writes={name: t.cpu() for name, t in writes.items()},
    )
    if streams is None:
        torch.cuda.synchronize()
        return kda

    x_in, res, post_in, comb_in = streams

    def pre(w):
        # the layer's _hc_pre: the attention sub-block's, and the FFN's past 16 rows
        out = mhc.hc_pre(
            x=res.reshape(n, HC_MULT * HIDDEN),
            hc_fn=w.hc_fn,
            hc_scale=w.hc_scale,
            hc_base=w.hc_base,
            hc_mult=HC_MULT,
            rms_eps=EPS,
            hc_eps=HC_EPS,
            sinkhorn_iters=SINKHORN_ITERS,
            post_mult_value=HC_POST_MULT,
            hc_norm_weight=None,
            out_norm_weight=w.g_norm,
            out_norm_eps=EPS,
        )
        return out[2].reshape(n, HC_MULT).float().cpu()

    def boundary(w):
        # the layer's hc_ffn_post_pre: the attention's post fused with the FFN's pre
        out = apply_mhc_post_pre_boundary(
            layer_input=x_in,
            residual=res,
            post=post_in,
            comb=comb_in,
            hc_fn=w.hc_fn,
            hc_scale=w.hc_scale,
            hc_base=w.hc_base,
            hc_mult=HC_MULT,
            rms_eps=EPS,
            hc_eps=HC_EPS,
            hc_post_mult=HC_POST_MULT,
            sinkhorn_iters=SINKHORN_ITERS,
            norm_weight=w.g_norm,
            norm_eps=EPS,
            fn_transpose=True,
        )
        if out is None:
            raise SystemExit("--check-band: SGLang's fused mHC boundary did not run")
        return out[2].reshape(n, HC_MULT).float().cpu()

    if not mhc._use_aiter_mhc():
        raise SystemExit("--check-band: SGLang's mHC pre is not on AITER here")
    posts = {"attention": pre(attn), "FFN": boundary(ffn)}
    post_pre = pre(ffn)
    if mhc._AITER_MHC_RUNTIME_DISABLED:
        raise SystemExit("--check-band: AITER's mHC pre did not run (see the log)")
    torch.cuda.synchronize()
    return dict(kda, post=posts, post_pre=post_pre)


def _bits(t: torch.Tensor) -> torch.Tensor:
    width = torch.int16 if t.dtype == torch.bfloat16 else torch.int32
    return t.contiguous().view(width)


def _hex(t: torch.Tensor) -> str:
    n = 4 if t.dtype == torch.bfloat16 else 8
    mask = (1 << (4 * n)) - 1
    return "[" + " ".join(f"{int(v) & mask:0{n}x}" for v in _bits(t).tolist()) + "]"


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and bool((_bits(a) == _bits(b)).all())


def _one_value(col: torch.Tensor) -> bool:
    return bool((_bits(col) == _bits(col)[0]).all())


def _key_scale(state: torch.Tensor):
    """The scale ``HEAD_GATE``'s state gives for a head with the one key of 1024
    (its column 0 is 16 x (1024 x s)): (1024 x s as f32, the same in every row)."""
    col = state[HEAD_GATE][:, 0]
    return (col[0].double() / HALF_V).float(), _one_value(col)


def silu_columns(state: torch.Tensor, silu_k: torch.Tensor):
    """``HEAD_SILU``'s state [128, 128] against the conv's keys ``silu_k`` [128] (bf16):
    (a point: every row of its column is 16 x (key x s) with one f32 rounding, s read
    from the column of the key 2^-101; the keys the columns give, for the record; s is
    one value over the rows)."""
    ctl = state[:, TINY_COL]
    s = (ctl[0].double() / (HALF_V * K_TINY / 2)).float()
    want = (silu_k[: len(POINTS)].float() * s) * HALF_V + 0.0
    same = [
        _same(state[:, c], want[c].expand(state.shape[0])) for c in range(len(POINTS))
    ]
    read = (state[0, : len(POINTS)].double() / (HALF_V * s.double())).tolist()
    return same, read, _one_value(ctl)


def beta_of(state: torch.Tensor):
    """The betas a path's state gives, f32 [points], when its key scale is a power of
    two (SGLang's: 1024 / sqrt(2^20) is 1): column 0 of a beta head is (beta x 32) x
    (1024 x s). None when the scale is not a power of two."""
    ks, one = _key_scale(state)
    if not one or not math.isfinite(float(ks)) or math.frexp(float(ks))[0] != 0.5:
        return None
    col = torch.stack([state[HEAD_BETA + i][0, 0] for i in range(len(POINTS))])
    return (col.double() / (V_VALUE * ks.double())).float()


def beta_columns(state: torch.Tensor, beta: torch.Tensor):
    """A path's beta heads against the betas ``beta`` [points] (f32): (a point: every
    row of the head's column 0 is (beta x 32) x (1024 x s) with one f32 rounding, the
    scale read from ``HEAD_GATE``; the scale is one value over the rows)."""
    ks, one = _key_scale(state)
    want = ((beta * V_VALUE) * ks) + 0.0
    same = [
        _same(state[HEAD_BETA + i][:, 0], want[i].expand(state.shape[1]))
        for i in range(len(POINTS))
    ]
    return same, one


def bf16_steps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How many bf16 values apart two bf16 tensors are, element by element."""

    def line(t):
        i = _bits(t).int()
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return (line(a) - line(b)).abs()


def kda_step(d: dict, what: str, kind: str) -> bool:
    """Print and judge how far a launch's KDA step on weights and a state as drawn
    is from SGLang's whole step (conv, recurrence, gated output norm) on the same
    projections and the same committed state. ``d``: ``y`` [n, P] the launch's head
    outputs (bf16), ``writes`` the state its step wrote, by name and in the shapes
    of ``sglang_refs``' ``writes``, ``ref`` (``sglang_refs``); ``kind``: the
    launch's (``kda`` or ``dense``). True when

    - every row of the head outputs is within ``bounds_gfx942.KDA_STEP_ROW_REL`` of
      SGLang's row (relative L2, the package's ``check._by_row``);
    - each written state, as one value (the package's ``check._metrics``, as its
      check mode takes a layer's state), is within every bound the spec's
      ``NUMERICS`` has for ``<kind>.<name>``, SGLang's own rows are written (no NaN
      left of the scratch's fill, not all zero), and the spec has a bound for it.

    How many values are SGLang's bits is printed and not judged."""
    import bounds_gfx942 as bounds

    from sgl_amd_mono.glm53_flash.check import _by_row, _metrics
    from sgl_amd_mono.glm53_flash.spec import NUMERICS

    ref = d["ref"]
    y, yr = d["y"], ref["y"]
    ok = bounds.judge_rows(
        what,
        "the head outputs of the KDA step against SGLang's whole step "
        f"({ref['served']}), a row's relative L2",
        _by_row(y, yr, y.shape[0]),
        bounds.KDA_STEP_ROW_REL,
    )
    steps = bf16_steps(y, yr)
    print(
        f"{what}: (not judged) of the {steps.numel()} head outputs "
        f"{int((steps == 0).sum())} are SGLang's bits "
        f"({100.0 * float((steps == 0).float().mean()):.3f} %), "
        f"{int((steps == 1).sum())} are one bf16 value off, {int((steps > 1).sum())} "
        f"farther (the farthest {int(steps.max())})",
        flush=True,
    )
    for name, theirs in ref["writes"].items():
        mine = d["writes"][name]
        t32 = theirs.float()
        written = bool(torch.isfinite(t32).all()) and bool((t32 != 0).any())
        values = _metrics(mine, theirs)
        judged = []
        for metric, v in values.items():
            bound = NUMERICS.bounds.get(f"{kind}.{name}.{metric}")
            if bound is None:
                continue
            within = v >= bound if metric == "cosine" else v <= bound
            judged.append(within)
            print(
                f"{what}: the step's {name} against SGLang's: {kind}.{name}.{metric} "
                f"{v:.6g}, the spec's bound {bound:g}: within {within}",
                flush=True,
            )
        same = int((_bits(mine) == _bits(theirs.to(mine.dtype))).sum())
        print(
            f"{what}: the step's {name}: SGLang's own rows are written {written}; "
            f"the spec has {len(judged)} bound(s) for {kind}.{name}; (not judged) "
            f"{same} of {mine.numel()} values are SGLang's bits, "
            + " ".join(f"{k} {v:.6g}" for k, v in values.items()),
            flush=True,
        )
        ok = ok and written and bool(judged) and all(judged)
    return ok


def verdict(d: dict, what: str) -> bool:
    """Print and judge what a launch made of the probes. ``d``: ``state`` [H, 128,
    128] the launch's recurrent state after row 0 of request 0, ``b`` [H] and ``g2``
    [P] its beta and output gate pre-activations of that row, ``y`` [n, P] its head
    outputs, ``post`` its post gates [n, HC_MULT] of the two sub-blocks, ``ref``
    (``sglang_refs``). True when every pre-activation is where it was put, the
    launch's values at every point are SGLang's bit for bit, and SGLang's own paths
    agree with each other."""
    KD, N = KDA_DIM, len(POINTS)
    ref, st = d["ref"], d["state"]
    refs = {name: s for name, (_, s) in ref["paths"].items()}
    b = d["b"][HEAD_BETA : HEAD_BETA + N].float()
    g = d["g2"][HEAD_GATE * KD : HEAD_GATE * KD + N].float()
    zero = [float(d["b"][h]) == 0.0 for h in (HEAD_SILU, HEAD_GATE)]
    placed = b.tolist() == list(POINTS) and g.tolist() == list(POINTS) and all(zero)
    print(
        f"{what}: pre-activations as placed {placed}: beta {b.tolist()} (and 0 on "
        f"the two heads that take 0.5: {zero}), output gate {g.tolist()}; wanted "
        f"{list(POINTS)}",
        flush=True,
    )
    ok, agree = placed, True

    silu_k = ref["silu"][d["P"] + HEAD_SILU * KD : d["P"] + (HEAD_SILU + 1) * KD]
    for name, s in [("the launch", st)] + [
        (f"SGLang's {k}", v) for k, v in refs.items()
    ]:
        same, read, one = silu_columns(s[HEAD_SILU], silu_k)
        print(
            f"{what}: KDA conv SiLU at {list(POINTS)}: SGLang's conv gives "
            f"{[f'{v:.6g}' for v in silu_k[:N].float().tolist()]} (bf16 "
            f"{_hex(silu_k[:N])}); the state of {name} reads "
            f"{[f'{v:.6g}' for v in read]}: it is SGLang's values times the head's "
            f"key scale {same}, one scale over its rows {one}",
            flush=True,
        )
        if name == "the launch":
            ok = ok and all(same) and one
        else:
            agree = agree and all(same) and one

    betas = {k: beta_of(v) for k, v in refs.items()}
    served = betas[ref["served"]]
    if served is None:
        print(
            f"{what}: beta: SGLang's {ref['served']} has a key scale that is not a "
            "power of two: its betas cannot be read",
            flush=True,
        )
        ok = False
    else:
        for k, v in betas.items():
            agree = agree and v is not None and _same(v, served)
        same, one = beta_columns(st, served)
        mine = beta_of(st)
        print(
            f"{what}: KDA beta at {list(POINTS)}: SGLang's {ref['served']} gives "
            f"{[f'{v:.6g}' for v in served.tolist()]} (f32 {_hex(served)}); the "
            f"launch's state is (beta x 32) x its key scale {same}, one scale over "
            f"its rows {one}"
            + (f"; read from it: f32 {_hex(mine)}" if mine is not None else "")
            + "".join(
                f"; SGLang's {k}: f32 {_hex(v) if v is not None else 'not readable'}"
                for k, v in betas.items()
                if k != ref["served"]
            ),
            flush=True,
        )
        ok = ok and all(same) and one

    lo = HEAD_GATE * KD
    y, yr = d["y"][0, lo : lo + KD], ref["y"][0, lo : lo + KD]
    same = [_same(y[e : e + 1], yr[e : e + 1]) for e in range(N)]
    print(
        f"{what}: KDA output gate at {list(POINTS)}: SGLang's gated norm gives bf16 "
        f"{_hex(yr[:N])}, the launch {_hex(y[:N])}: equal {same}; of the head's "
        f"{KD} outputs {int((_bits(y) == _bits(yr)).sum())} are SGLang's bits",
        flush=True,
    )
    ok = ok and all(same)

    for name, by in (("attention", "hc_pre"), ("FFN", "fused boundary")):
        p, pr = d["post"][name].float(), ref["post"][name]
        same = [_same(p[:, i], pr[:, i]) for i in range(HC_MULT)]
        other = ""
        if name == "FFN":
            pre = _same(ref["post_pre"], pr)
            other = f"; SGLang's hc_pre gives the boundary's bits {pre}"
            agree = agree and pre
        print(
            f"{what}: mHC post gate ({name}) at "
            f"{[POINTS[i % N] for i in range(HC_MULT)]}: SGLang's {by} gives f32 "
            f"{_hex(pr[0])}, the launch {_hex(p[0])}: equal on every row {same}"
            f"{other}",
            flush=True,
        )
        ok = ok and all(same)

    # not judged: the heads as drawn, where the launch and SGLang differ in the order
    # of their sums and in the last place of their exp
    free = slice((HEAD_GATE + 1) * KD, d["P"])
    steps = bf16_steps(d["y"][:, free], ref["y"][:, free])
    print(
        f"{what}: (not judged) the {steps.numel()} head outputs of the heads as "
        f"drawn: {int((steps == 0).sum())} are SGLang's bits, {int((steps == 1).sum())} "
        f"one bf16 value off, the farthest {int(steps.max()) if steps.numel() else 0}",
        flush=True,
    )
    if not agree:
        print(
            f"{what}: SGLANG'S OWN PATHS DIFFER on these inputs (the lines above): "
            "the reference is not one value",
            flush=True,
        )
    return ok and agree
