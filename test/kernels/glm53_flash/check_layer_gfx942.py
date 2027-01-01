# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sgl-amd-mono#268 at 53ef802e1f (Apache-2.0):
# test/kernels/glm53_flash/check_layer.py (the block-FP8 experts on random
# weights and the f32 MoE reference of --check-moe)
"""Run the GLM-5.3-Flash gfx942 (MI300X) layer launch on random weights in SGLang's
layouts under torchrun (TP4): ``torchrun --nproc-per-node 4
test/kernels/glm53_flash/check_layer_gfx942.py --kind kda --ep --verify 6 --rows 6``.
The gfx942 copy of ``check_layer.py``: FP8 is FNUZ as SGLang presents it on MI300X
(bytes quantized against 224, the block scales that go with them), the experts are
block FP8 only, and the f32 references quantize the experts' activations as the gfx942
launch does, which is as SGLang does there (one f32 scale a 128-value block, its
largest magnitude times f32(1 / 240); the mid rounded to bf16 first).

Kinds: ``ffn`` (the MoE alone), ``kda``, ``dense`` (KDA and the dense FP8 MLP),
``embed`` (the dense layer 0 from the step's tokens) and ``head`` (the tail). gfx942
has no sparse-attention launch (SGLang's own layer runs those layers), so the kind
``dsa`` and its checks are not here.
Every rank must finish with no error word set and the same output (the TP sums run in
rank order); the compiled launch must fit a resident workgroup (LDS, registers, no
stack). ``--writes``: the launch changes exactly its valid rows' state;
``--compare-shuffled``: a dense launch on AITER-shuffled FP8 weights equals the
row-major one bitwise; ``--check-routing``: the top-8 equals SGLang's router's and
the route weights are its bits, on keys that tie and on biases as a
checkpoint holds them; ``--check-dense``: the dense MLP's output
against an f32 MLP on the launch's own FFN input; ``--check-embed``: the launch from
the tokens equals the dense launch on the gathered embedding rows, and writes the
spec's step tables (with ``--verify`` L: both in their verify form); ``--check-head``: the tail's logits against a torch tail and an
f32 tail; ``--replays N``: a graph of ``--layers`` launches (with ``--verify`` L: of
one verify launch) gives, in each of N replays on inputs of its own, the bytes an
eager step makes of those inputs; ``--verify L`` (``kda``): an MTP verify launch of
L rows a request
equals its tokens' L decode launches bitwise; ``--chain N`` (with ``--verify L``,
``kda`` or ``dense``): N such steps in a row, every request committing a random
1 .. L accepted rows after a step, against a decode chain of the same tokens: the
committed states are the same bytes after every step; ``--check-state-bf16``: a launch on a
bf16 recurrent state equals the f32 launch on the same values; ``--check-moe``
(``ffn``): the MoE's output against an f32 MoE on the launch's own FFN input, slots
and route weights; ``--check-act`` (``ffn``): the FP8 bytes and block scales the launch
makes of its FFN input rows and of its mids against AITER's ``per_1x128`` quantizer on
the same rows, byte for byte, and the shared expert's FP8 mid against the one a
server's own two kernels make of the same FP8 input rows; ``--check-fused-moe``
(``ffn``): a row's routed experts, summed, against SGLang's own call for them (its
AITER runner, which calls ``aiter.fused_moe``) on the launch's FFN input rows, slots
and route weights. ``--act-gain G`` (``--check-act``, ``--check-moe``,
``--check-fused-moe``): FFN input rows G times a norm's, so that at 4 the experts'
gate and up sums pass the SwiGLU limit and the clamp is in what is compared.

gfx942 adds: ``--check-twice``: the same inputs and state twice give the same bytes
(outputs and writes; with ``--verify`` a verify launch); ``--check-rows``: a row's
(with ``--verify`` a request's rows') outputs and writes do not change when the other
rows of the step change or the rows are permuted; ``--check-widths A,B``: a
request's rows come out the same bytes at two widths (every sum of a row has one
order, whatever the width); ``--check-entry``: a launch given ``x = 0, post = 1,
comb = I`` takes the streams it is handed (the entry after a layer that ran outside
the launches); ``--check-saturated``: gate pre-activations past the overflow of the
f32 exp give SGLang's values (a KDA decay of 1: the state kept bit for bit; a post
of 0; ``ffn``: the shared expert's mid a zero, as a server's kernels make it), not
a NaN; ``--check-band`` (``kda``, ``dense``): pre-activations next to that overflow,
where 1 + exp(-x) is finite and its reciprocal is below the smallest normal f32 (-88.5,
-88, -87.5): the KDA conv SiLU, the beta gate, the output gate and both mHC post gates
are the bits SGLang's own functions make of the launch's inputs (``band_gfx942.py``);
``--shuffled`` (``--check-band``, ``--check-kda-step``, ``--check-boundary`` and
``--digest`` on ``dense``; ``--check-embed`` with ``--verify`` L; ``--replays`` with
``--verify`` L on ``dense`` or ``embed``): the check's dense launches take
AITER-shuffled FP8 weights, the layout a server's dense launches read
(``FlashBuild.dense_shuffled``; without it they are row-major);
``--check-kda-step`` (``kda``, ``dense``): the launch's KDA step on weights, inputs
and a state as drawn, three draws, against SGLang's whole KDA step on the same
inputs: every row of the head outputs within a bound (``bounds_gfx942.py``), the
state the step writes within the spec's bounds for it;
``--check-boundary`` (``ffn``, ``kda``, ``dense``): the same for the mHC boundaries
(the owed post, the attention input, the FFN boundary), every row of each value
handed over against SGLang's layer on the launch's own values, and SGLang's layer
answering with the kernels a server's has (``boundary_gfx942.py``);
``--digest FILE``: compares the digests of a
launch's outputs and writes on fixed inputs with the ones recorded in FILE.json
(what a later version that keeps the arithmetic must reproduce); a launch that is
not in the table fails, and ``--record-digest`` records it; with ``--stop`` the
launch is built with the stop a server's has, with ``--shuffled`` a dense one takes
AITER-shuffled FP8, and either must give the digests recorded under its name.

``--timeline N``: where a launch's time goes, stage by stage. A step of ``--layers``
launches of one kind in the form a server builds (``--verify`` L rows a request,
shuffled dense FP8, a failed wait stops the launch), each layer on its own random
weights and state, is built with ``FlashBuild.timeline`` and replayed N times as a
graph; after each replay the marks every CTA stored (``layout.TL_MARKS``) are read
back and reduced (``timeline_gfx942.py``): a rank prints, a mark, when its first,
median and last CTA took it, each stage's share of the launch's length and a CTA's
own time between marks. ``--timeline-off``: the same step without the marks, for the
launch's time alone (the two must agree: the marks cost a store a stage).

``--fail-stop`` (``kda`` or ``dense`` with ``--verify``): the fail-stop test's worker,
one process a rank and not under torchrun. The verify launch in the form a server
builds (a failed wait stops the launch) runs ``--launches`` steps and prints a line
a completed step; ``SGLANG_AMD_MONO_FAULT_INJECT=rank:site:after`` stalls that rank's
wait at ``site`` from step ``after`` on, which must stop the launch on every rank.

``--ep``: the MoE under expert parallel, as SGLang holds it on MI300X at ``--ep-size``
= ``--tp-size``: a rank has its ``288 / tp`` whole routed experts (global ids
``rank * 288 / tp ..``, intermediate width 2048) and its TP slice of the shared expert
(width ``2048 / tp``). Every check above that runs a MoE launch takes it. With it
``--check-moe`` also steers the routing (a router built for the launch's own FFN
input): rows whose 8 experts are all one rank's (every other rank then has none of
that row), rows spread over the ranks, the first and last expert of every rank, two
rows on the same experts. ``--ep-local``: the expert-parallel MoE stages on experts
sliced by TP (every slot on this rank), against the same reference as the TP-sliced
launch.

``--expert-major``: the MoE launches of the run take the expert-major stages
(``FlashBuild.grouped``: an expert's weights read once for every row that picks it)
instead of the row-major ones; every check above then runs on them, and ``--digest``
compares with the digests recorded from the row-major launch. ``--check-major``
(``ffn``, or ``kda`` with or without ``--verify``): the row-major and the expert-major
launch on the same weights, inputs, state and routing, over routings steered to share
experts between rows in every way (``major_route_plans``): the outputs, the state
writes and every (row, slot)'s mid and quantized mid are the same bytes."""

import argparse
import gc
import os
import sys
import time

import torch
import torch.distributed as dist

from sgl_amd_mono.glm53_flash.gfx942.config import (
    ACT_BLOCK,
    ACT_FLOOR,
    ACT_MAX,
    DENSE_INTER,
    FP8_MAX,
    GLOBAL_INTER,
    HC_MULT,
    HIDDEN,
    KDA_PARTS,
    N_EXPERTS,
    VOCAB,
)

# FP8 on gfx942 is FNUZ: SGLang loads the checkpoint's E4M3 bytes as this dtype and
# doubles the block scales; a tensor quantized against FP8_MAX (224) with its own
# scale holds the same bytes
FP8 = torch.float8_e4m3fnuz
N_MIX = HC_MULT * (2 + HC_MULT)
# ``--ep``: a rank holds 288 / tp whole routed experts and its slice of the shared one;
# ``--ep-local``: the expert-parallel stages on experts sliced by TP (all of them local)
EP = False
EP_LOCAL = False
# ``--expert-major``: the MoE launches take the expert-major stages
MAJOR = False
# ``--act-gain``: the MoE's FFN norm weight times this, so the FFN input rows are that
# much larger than a norm's. At 1 an expert's gate and up sums on the random weights
# stay inside the SwiGLU limit (a standard deviation of about 1.3 against 10); at 4
# some 2% of the gates and 5% of the ups are past it, and a check sees the clamp.
ACT_GAIN = 1.0
# what the FP8-input reference (``_mid_ref``) clamped since it was last zeroed: gates past
# the SwiGLU limit, ups past it either way, values of each
_CLAMPED = [0, 0, 0]


def moe_key(tp: int, rows: int) -> dict:
    """The ``FlashBuild`` fields that say how a MoE launch of ``rows`` rows holds its
    experts: expert parallel (``--ep``: whole experts a rank; ``--ep-local``: the
    same stages on experts sliced by TP, every slot on the rank), row-major at every
    width or, with ``--expert-major``, expert-major. gfx942 has no other MoE stages."""
    if EP:
        return dict(
            inter=GLOBAL_INTER,
            experts=N_EXPERTS // tp,
            shared_inter=GLOBAL_INTER // tp,
            grouped=MAJOR,
        )
    if EP_LOCAL:
        return dict(inter=GLOBAL_INTER // tp, experts=N_EXPERTS, grouped=MAJOR)
    raise SystemExit(
        "gfx942 builds the MoE under expert parallel only: add --ep (or --ep-local)"
    )


# added to every generator's seed: ``--timeline`` draws each layer of its step its own
# weights and state with it (0: the draws every other check and the recorded outputs use)
SEED_SHIFT = 0


def _gen(seed: int, device) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed + SEED_SHIFT)


# the draws of its inputs and state that a check against SGLang on values as drawn
# takes in one run
DRAWS = 3


def _drawn(draw: int, make):
    """``make()`` with every generator's seed moved for draw ``draw`` (0: the draw
    every other check takes): another draw of whatever it draws."""
    global SEED_SHIFT
    was = SEED_SHIFT
    SEED_SHIFT = was + 1000 * draw
    try:
        return make()
    finally:
        SEED_SHIFT = was


def _fp8_experts(g, E: int, rank: int, tp: int, device):
    """Random block-FP8 experts as this rank's shard in SGLang's post-load AITER
    layout (fp8.py ``Fp8MoEMethod``): w13 [E, 2 inter, HIDDEN] (its gate rows, then
    its up rows) and w2 [E, HIDDEN, inter], (16, 16)-shuffled, with f32 128 x 128
    block scales; each expert quantized from a bf16-like N(0, 0.02^2) matrix."""
    from aiter.ops.shuffle import shuffle_weight

    full, inter = GLOBAL_INTER, GLOBAL_INTER // tp
    lo, hi = rank * inter, (rank + 1) * inter
    b0, b1 = lo // 128, hi // 128
    w13 = torch.empty(E, 2 * inter, HIDDEN, dtype=FP8, device=device)
    s13 = torch.empty(E, 2 * inter // 128, HIDDEN // 128, device=device)
    w2 = torch.empty(E, HIDDEN, inter, dtype=FP8, device=device)
    s2 = torch.empty(E, HIDDEN // 128, inter // 128, device=device)
    fb = full // 128
    for e in range(E):
        q, s = _fp8_block(
            torch.randn(2 * full, HIDDEN, generator=g, device=device) * 0.02
        )
        w13[e] = torch.cat([q[lo:hi], q[full + lo : full + hi]])
        s13[e] = torch.cat([s[b0:b1], s[fb + b0 : fb + b1]])
        q, s = _fp8_block(torch.randn(HIDDEN, full, generator=g, device=device) * 0.02)
        w2[e], s2[e] = q[:, lo:hi], s[:, b0:b1]
    return shuffle_weight(w13, (16, 16)), s13, shuffle_weight(w2, (16, 16)), s2


def _fp8_expert(seed: int, device):
    """One whole random block-FP8 expert, row-major: gate | up [2 x 2048, HIDDEN] and
    down [HIDDEN, 2048] quantized from bf16-like N(0, 0.02^2) matrices, each with its
    f32 128 x 128 block scales. Drawn from its own seed: any rank can rebuild it."""
    g = _gen(seed, device)
    full = GLOBAL_INTER
    ug = _fp8_block(torch.randn(2 * full, HIDDEN, generator=g, device=device) * 0.02)
    dn = _fp8_block(torch.randn(HIDDEN, full, generator=g, device=device) * 0.02)
    return ug, dn


def _fp8_experts_ep(rank: int, tp: int, device):
    """This rank's experts under expert parallel in SGLang's post-load AITER layout
    (fp8.py ``Fp8MoEMethod`` at ep_size == tp_size): its ``E = 288 / tp`` whole routed
    experts, global ids ``rank * E ..``: w13 [E, 2 x 2048, HIDDEN] (gate rows, then up
    rows) and w2 [E, HIDDEN, 2048], (16, 16)-shuffled, with f32 128 x 128 block scales
    [E, 32, 32] and [E, 32, 16]; and its TP slice of the shared expert (never fused on
    MI300X): gate | up [2 x 2048 / tp, HIDDEN] and down [HIDDEN, 2048 / tp], shuffled
    as SGLang shuffles a block-FP8 linear there, scales [2 x 16 / tp, 32] and
    [32, 16 / tp]. Returns (routed w_ug, s_ug, w_dn, s_dn), (shared the same four)."""
    from aiter.ops.shuffle import shuffle_weight

    E, full = N_EXPERTS // tp, GLOBAL_INTER
    w13 = torch.empty(E, 2 * full, HIDDEN, dtype=FP8, device=device)
    s13 = torch.empty(E, 2 * full // 128, HIDDEN // 128, device=device)
    w2 = torch.empty(E, HIDDEN, full, dtype=FP8, device=device)
    s2 = torch.empty(E, HIDDEN // 128, full // 128, device=device)
    for i in range(E):
        (w13[i], s13[i]), (w2[i], s2[i]) = _fp8_expert(1000 + rank * E + i, device)
    routed = (shuffle_weight(w13, (16, 16)), s13, shuffle_weight(w2, (16, 16)), s2)
    inter = full // tp
    lo, hi = rank * inter, (rank + 1) * inter
    b0, b1, fb = lo // 128, hi // 128, full // 128
    (q, s), (qd, sd) = _fp8_expert(999, device)
    shared = (
        shuffle_weight(torch.cat([q[lo:hi], q[full + lo : full + hi]]), (16, 16)),
        torch.cat([s[b0:b1], s[fb + b0 : fb + b1]]).contiguous(),
        shuffle_weight(qd[:, lo:hi].contiguous(), (16, 16)),
        sd[:, b0:b1].contiguous(),
    )
    return routed, shared


def ffn_weights(rank: int, tp: int, device):
    """One MoE layer's random weights (every rank builds the same) as this rank's
    shard in SGLang's post-load layout: block FP8 (the only experts gfx942 serves).
    Experts sliced by TP: the shared expert is slot 288 of the routed tensors. With
    ``--ep``: the rank's whole routed experts and its slice of the shared one, apart."""
    g = _gen(0, device)
    if EP:
        routed, shared = _fp8_experts_ep(rank, tp, device)
        first = rank * (N_EXPERTS // tp)
        return _ffn(g, device, routed, fp8=True, shared=shared, first_expert=first)
    experts = _fp8_experts(g, N_EXPERTS + 1, rank, tp, device)
    return _ffn(g, device, experts, fp8=True)


def _ffn(g, device, experts, fp8: bool = False, shared=None, first_expert=None):
    """``FlashFfnWeights`` on the routed experts ``experts`` (w_ug, s_ug, w_dn,
    s_dn) and a random router and FFN mHC; the shared expert is ``shared`` (its four
    tensors) or slot 288 of the routed ones. ``first_expert`` (expert parallel): the
    global id of the rank's first expert, which the host's weights carry with the
    experts' shape for its op to check against the build key."""
    from sgl_amd_mono.glm53_flash.gfx942.packing import pack_bf16
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashFfnWeights

    w_ug, s_ug, w_dn, s_dn = experts
    if shared is None:
        shared = (w_ug[N_EXPERTS], s_ug[N_EXPERTS], w_dn[N_EXPERTS], s_dn[N_EXPERTS])
    held = {}
    if first_expert is not None:
        held = dict(
            experts=w_ug.shape[0],
            first_expert=first_expert,
            inter=w_dn.shape[2],
            shared_inter=shared[2].shape[1],
        )
    w_r = (torch.randn(N_EXPERTS, HIDDEN, generator=g, device=device) * 0.02).bfloat16()
    bias = (torch.rand(N_EXPERTS, generator=g, device=device) - 0.5) * 0.2
    return FlashFfnWeights(
        w_r=pack_bf16(w_r),
        bias=bias,
        w_ug=w_ug,
        s_ug=s_ug,
        w_dn=w_dn,
        s_dn=s_dn,
        w_sh_ug=shared[0],
        s_sh_ug=shared[1],
        w_sh_dn=shared[2],
        s_sh_dn=shared[3],
        **held,
        hc_fn=torch.randn(N_MIX, HC_MULT * HIDDEN, generator=g, device=device) * 0.01,
        hc_scale=torch.rand(3, generator=g, device=device) + 0.5,
        hc_base=torch.randn(N_MIX, generator=g, device=device) * 0.1,
        g_norm=(
            ACT_GAIN * (1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device))
        ).bfloat16(),
        fp8=fp8,
    )


def kda_weights(rank: int, tp: int, device):
    """One KDA layer's random attention weights (every rank builds the same) as this
    rank's shard in SGLang's post-load layout."""
    from sgl_amd_mono.glm53_flash.gfx942.config import (
        KDA_DIM,
        KDA_HEADS,
        KDA_PROJ,
    )
    from sgl_amd_mono.glm53_flash.gfx942.runner import (
        FlashKdaWeights,
    )

    g = _gen(1, device)
    D, PF, HF = KDA_DIM, KDA_PROJ, KDA_HEADS
    P, H = PF // tp, HF // tp

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=g, device=device) * scale

    def sh(t, n):
        return t[rank * n : (rank + 1) * n]

    wq, wk, wv = (rnd(PF, HIDDEN, scale=HIDDEN**-0.5) for _ in range(3))
    wb = rnd(HF, HIDDEN, scale=HIDDEN**-0.5)
    wfa, wga = (rnd(D, HIDDEN, scale=HIDDEN**-0.5) for _ in range(2))
    w_fb, w_gb = (rnd(PF, D, scale=D**-0.5).bfloat16() for _ in range(2))
    w_o = rnd(HIDDEN, PF, scale=PF**-0.5).bfloat16()
    conv = rnd(3, PF, 4, scale=0.5)
    a_log = torch.log(torch.rand(HF, generator=g, device=device) * 8 + 1)
    return FlashKdaWeights(
        hc_fn=rnd(N_MIX, HC_MULT * HIDDEN, scale=0.01),
        hc_scale=torch.rand(3, generator=g, device=device) + 0.5,
        hc_base=rnd(N_MIX, scale=0.1),
        g_norm=(1 + 0.1 * rnd(HIDDEN)).bfloat16(),
        w_in=torch.cat(
            [sh(wq, P), sh(wk, P), sh(wv, P), sh(wb, H), wfa, wga]
        ).bfloat16(),
        w_fb=sh(w_fb, P).contiguous(),
        w_gb=sh(w_gb, P).contiguous(),
        conv_w=torch.cat([sh(conv[i], P) for i in range(3)]).contiguous(),
        a_log=sh(a_log, H).contiguous(),
        dt_bias=sh(rnd(PF, scale=0.5), P).contiguous(),
        w_on=(1 + 0.1 * rnd(D)).float(),
        w_o=w_o[:, rank * P : (rank + 1) * P].contiguous(),
    )


def pooled(ffn, pool: int, tp: int):
    """``ffn`` with its routing kept to ``pool`` experts, the first ``pool`` / ranks
    of every rank (``--pool``; 0: all 288): every other expert's bias is 4 lower,
    below any key of the pool's (a sigmoid plus a bias within 0.1). The pool's keys
    are untouched, so a row's 8 experts are its best 8 of the pool: a step of 6 rows
    on a pool of 72 has about as many different experts as a served step has."""
    from msgspec.structs import replace

    if not pool:
        return ffn
    out = torch.arange(N_EXPERTS, device=ffn.bias.device) % (N_EXPERTS // tp)
    return replace(ffn, bias=ffn.bias - 4.0 * (out >= pool // tp))


def kda_state(rows: int, tp: int, device):
    """SGLang's KDA state pool: bf16 conv [slots, 3, 3P], f32 recurrent
    [slots, H, 128, 128]; slot 0 is the padding slot."""
    from sgl_amd_mono.glm53_flash.gfx942.config import (
        KDA_DIM,
        KDA_HEADS,
        KDA_PROJ,
    )
    from sgl_amd_mono.glm53_flash.gfx942.runner import (
        FlashKdaState,
    )

    g = _gen(3, device)
    P, H, slots = KDA_PROJ // tp, KDA_HEADS // tp, rows + 2
    conv = torch.randn(slots, 3, 3 * P, generator=g, device=device).bfloat16()
    rec = torch.randn(slots, H, KDA_DIM, KDA_DIM, generator=g, device=device) * 0.05
    idx = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
    return FlashKdaState(conv_state=conv, rec_state=rec), idx


def _fp8_block(w):
    """FP8 (FNUZ) with f32 128 x 128 block scales, as SGLang holds a block-FP8
    weight on gfx942: (q, scales)."""
    R, K = w.shape
    wb = w.float().view(R // 128, 128, K // 128, 128)
    s = wb.abs().amax((1, 3)) / FP8_MAX + 1e-12
    q = (wb / s[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q.view(R, K), s.contiguous()


def layer_inputs(rows: int, device, seed: int = 7):
    """The previous layer's (x, residual, post, comb), its FFN post owed."""
    g = _gen(seed, device)
    x = torch.randn(rows, HIDDEN, generator=g, device=device).bfloat16()
    res = torch.randn(rows, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
    post = torch.rand(rows, HC_MULT, 1, generator=g, device=device) * 2
    comb = torch.softmax(
        torch.randn(rows, HC_MULT, HC_MULT, generator=g, device=device), -1
    )
    return x, res, post, comb


def dense_weights(rank: int, tp: int, device, shuffled: bool = False):
    """One dense layer's random FFN weights (every rank builds the same) as this
    rank's shard: gate | up and down FP8 with 128 x 128 block scales, row-major or in
    AITER's (16, 16) layout."""
    from aiter.ops.shuffle import shuffle_weight

    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashDenseWeights

    g = _gen(4, device)
    I = DENSE_INTER // tp
    lo, hi = rank * I, (rank + 1) * I

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=g, device=device) * scale

    gate, gs = _fp8_block(rnd(DENSE_INTER, HIDDEN, scale=HIDDEN**-0.5))
    up, us = _fp8_block(rnd(DENSE_INTER, HIDDEN, scale=HIDDEN**-0.5))
    down, ds = _fp8_block(rnd(HIDDEN, DENSE_INTER, scale=DENSE_INTER**-0.5))
    w_ug = torch.cat([gate[lo:hi], up[lo:hi]]).contiguous()
    s_ug = torch.cat(
        [gs[lo // 128 : hi // 128], us[lo // 128 : hi // 128]]
    ).contiguous()
    w_dn = down[:, lo:hi].contiguous()
    s_dn = ds[:, lo // 128 : hi // 128].contiguous()
    if shuffled:
        w_ug, w_dn = shuffle_weight(w_ug, (16, 16)), shuffle_weight(w_dn, (16, 16))
    return FlashDenseWeights(
        w_ug=w_ug,
        s_ug=s_ug,
        w_dn=w_dn,
        s_dn=s_dn,
        hc_fn=rnd(N_MIX, HC_MULT * HIDDEN, scale=0.01),
        hc_scale=torch.rand(3, generator=g, device=device) + 0.5,
        hc_base=rnd(N_MIX, scale=0.1),
        g_norm=(1 + 0.1 * rnd(HIDDEN)).bfloat16(),
        shuffled=shuffled,
    )


# vocabulary rows a rank holds in the test's embedding (the launch takes any count)
EMBED_ROWS = 1024


def embedding(rank: int, tp: int, device):
    """A random vocab-parallel embedding of ``EMBED_ROWS`` rows a rank: this rank's
    shard, and the whole table."""
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashEmbedding

    g = _gen(6, device)
    table = torch.randn(tp * EMBED_ROWS, HIDDEN, generator=g, device=device).bfloat16()
    lo = rank * EMBED_ROWS
    shard = table[lo : lo + EMBED_ROWS].contiguous()
    return FlashEmbedding(weight=shard, start=lo, end=lo + EMBED_ROWS), table


# what the step's tables hold before a token launch writes them: a word the launch
# does not write keeps it
TABLE_FILL = 77


def step_inputs(n: int, width: int, tp: int, device) -> dict:
    """A step of ``n`` rows (int64, as SGLang's decode buffers hold them): tokens of
    every rank's shard, positions, MLA slots (row 1 SGLang's padding slot 0) and
    request rows; the KDA slot and row tables to write, of the width, filled with
    ``TABLE_FILL``."""
    from sgl_amd_mono.glm53_flash.gfx942.layout import ROW_WORDS

    g = _gen(8, device)
    ids = torch.randint(0, tp * EMBED_ROWS, (n,), generator=g, device=device)
    pos = torch.randint(0, 4000, (n,), generator=g, device=device)
    loc = torch.randint(256, 1 << 20, (n,), generator=g, device=device)
    if n > 1:
        loc[1] = 0
    rpi = torch.randint(1, 60, (n,), generator=g, device=device)
    return {
        "ids": ids,
        "positions": pos,
        "out_cache_loc": loc,
        "req_pool_indices": rpi,
        "slots": torch.full((width,), TABLE_FILL, dtype=torch.int32, device=device),
        "rows": torch.full(
            (width, ROW_WORDS), TABLE_FILL, dtype=torch.int32, device=device
        ),
    }


def spec_tables(step: dict, slots: torch.Tensor, width: int):
    """The KDA slot and row tables as the spec's own (torch) tables hold them, made
    from the step's inputs alone: a row's five words up to ``ROW_BT`` as the spec
    fills them, the words past it as ``step_inputs`` left them (no launch writes
    those)."""
    from sgl_amd_mono.glm53_flash.gfx942.config import KPOOL
    from sgl_amd_mono.glm53_flash.gfx942.layout import (
        ROW_BT,
        ROW_POOL_SLOT,
        ROW_POS,
        ROW_SLOT,
        ROW_TAIL_SLOT,
    )

    n = step["ids"].shape[0]
    kda = torch.zeros(width, dtype=torch.int32, device=slots.device)
    kda[:n] = slots[:n]
    rows = torch.full_like(step["rows"], TABLE_FILL)
    rows[:, : ROW_TAIL_SLOT + 1] = -1
    rows[:, ROW_BT] = 0
    loc = step["out_cache_loc"]
    valid = loc != 0
    none = torch.full_like(loc, -1)
    rows[:n, ROW_POS] = torch.where(valid, step["positions"], none).int()
    rows[:n, ROW_SLOT] = torch.where(valid, loc, none).int()
    rows[:n, ROW_POOL_SLOT] = torch.where(valid, loc // KPOOL, none).int()
    rows[:n, ROW_TAIL_SLOT] = torch.where(
        valid, step["req_pool_indices"] * KPOOL, none
    ).int()
    rows[:n, ROW_BT] = torch.arange(n, dtype=torch.int32, device=slots.device)
    return kda, rows


def head_weights(rank: int, tp: int, device):
    """The tail's random final-norm weight and this rank's LM-head rows (every rank
    builds the same whole head)."""
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashHeadWeights

    g = _gen(9, device)
    rows = VOCAB // tp
    w = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
    for r in range(tp):  # this rank's rows of the same random head, a shard at a time
        part = (torch.randn(rows, HIDDEN, generator=g, device=device) * 0.02).bfloat16()
        if r == rank:
            w.copy_(part)
    norm = (1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device)).bfloat16()
    return FlashHeadWeights(g_norm=norm, w_head=w)


def compare_shuffled(args, rank, tp, group, device) -> bool:
    """One dense launch on row-major and on AITER-shuffled FP8 weights: the outputs
    and every state write are the same bytes, the outputs finite, no error word set
    (two launches that failed alike would be the same bytes as well)."""
    if args.kind != "dense":
        raise SystemExit("--compare-shuffled takes --kind dense")
    results, words, finite = [], [], True
    for shuffled in (False, True):
        rt, launches, held, ins = build(
            args, "dense", rank, tp, group, device, shuffled=shuffled
        )
        op, kw = launches[0]
        out = op.launch(*ins, **kw)
        torch.cuda.synchronize()
        words += _error_words(rt)
        finite = finite and all(bool(torch.isfinite(t.float()).all()) for t in out)
        results.append([t.clone() for t in (*out, *held)])
        rt.close()
    same = all(_same_bytes(a, b) for a, b in zip(*results))
    print(
        f"rank {rank}: dense shuffled == row-major: {same}; outputs finite {finite}; "
        f"error words {words}",
        flush=True,
    )
    return same and finite and not any(words)


# --check-routing's routers (see tie_router and bias_router). The biases are f32 values
# in the ranges two layers of GLM-5.3-Flash's checkpoint hold (e_score_correction_bias,
# between 5 and 14.5 over its layers): one where bf16 values are 2^-5 apart, one where
# they are 2^-4 apart
TIE_GROUPS, TIE_MEMBERS = 24, 12
TIE_DELTA = 2.0**-12
BIAS_RANGES = ((6.18, 6.56), (12.29, 12.67))
# A demand on a negative control's power, not a tolerance: a bias rounded to bf16 must
# change one of a row's 8 experts in at least this share of a bias_router's rows, or
# the input cannot tell a launch that rounds the bias from one that does not. The
# share is chosen.
BF16_BIAS_SHARE = 0.15
# The launch's route weights against SGLang's: no bound, the same bits. Both are the
# same f32 operations in the same order on the 8 selected scores: their sum from 0 in
# the order they were picked, ROUTE_SCALE over that sum (one correctly rounded
# division), and each score times it. So with the same selected logits the weights are
# the same bits. A selected logit that is not SGLang's bf16 value (its projection's
# sum rounds to the other side) shows as a difference far above any rounding of these
# operations, and is not one this check lets through either.
# rows without a score (zero_score_router): the router's weight on its one column (a
# row's logits are -256 x |its value there|: below -128 where the value is 0.5 or
# more, and exp(128) is past the f32 range), and the draws
ZERO_GAIN = 256.0
ZERO_DRAWS = 2


def _checkpoint_bias(g, n: int, span, device) -> torch.Tensor:
    lo, hi = span
    return lo + (hi - lo) * torch.rand(n, generator=g, device=device)


def tie_router(ffn, device):
    """``ffn`` with a router whose keys tie: 24 groups of 12 experts at random ids.
    Group g reads column j_g with weight 1 and all its members have the bias b_g (a
    bf16 value, so that rounding the bias changes nothing here); its odd members add
    +-TIE_DELTA x column j2_g. A logit is one f32 sum of two exact products, the same
    in any order: a group's keys are equal wherever the odd members' logits round to
    column j_g's value in bf16 (most rows), and differ on f32 logits. Returns the
    weights and the plain router [288, HIDDEN] bf16."""
    from msgspec.structs import replace

    from sgl_amd_mono.glm53_flash.gfx942.packing import pack_bf16

    g = _gen(11, device)
    assert TIE_GROUPS * TIE_MEMBERS == N_EXPERTS
    ids = torch.randperm(N_EXPERTS, generator=g, device=device).view(
        TIE_GROUPS, TIE_MEMBERS
    )
    cols = torch.randperm(HIDDEN, generator=g, device=device)[: 2 * TIE_GROUPS]
    cols = cols.view(2, TIE_GROUPS)
    b = _checkpoint_bias(g, TIE_GROUPS, BIAS_RANGES[0], device).bfloat16().float()
    w = torch.zeros(N_EXPERTS, HIDDEN, device=device)
    bias = torch.zeros(N_EXPERTS, device=device)
    for grp in range(TIE_GROUPS):
        for m in range(TIE_MEMBERS):
            e = int(ids[grp, m])
            w[e, cols[0, grp]] = 1.0
            if m % 2:
                w[e, cols[1, grp]] = TIE_DELTA if m % 4 == 1 else -TIE_DELTA
            bias[e] = b[grp]
    w = w.bfloat16()
    return replace(ffn, w_r=pack_bf16(w), bias=bias), w


def bias_router(ffn, device, span):
    """``ffn`` with a router whose biases are as a checkpoint holds them: 288 f32
    values in ``span``, far closer to each other than the bf16 values there, so that
    rounding them to bf16 changes which experts come first. Expert e reads one
    column of its own with weight 1: its logit is that column's bf16 value, in any
    order of the sum. Returns the weights and the plain router [288, HIDDEN] bf16."""
    from msgspec.structs import replace

    from sgl_amd_mono.glm53_flash.gfx942.packing import pack_bf16

    g = _gen(12, device)
    cols = torch.randperm(HIDDEN, generator=g, device=device)[:N_EXPERTS]
    w = torch.zeros(N_EXPERTS, HIDDEN, device=device)
    w[torch.arange(N_EXPERTS, device=device), cols] = 1.0
    w = w.bfloat16()
    bias = _checkpoint_bias(g, N_EXPERTS, span, device)
    return replace(ffn, w_r=pack_bf16(w), bias=bias), w


def zero_score_router(ffn, device, a):
    """``ffn`` with a router that leaves row 0 of the FFN input rows ``a`` without a
    score: every expert reads the one column where row 0 is largest, with 256 x the
    opposite of its sign there, so that every logit of the row is far below -87.34
    (one exact product each, the same in any order) and every sigmoid's reciprocal
    is 0. A row's 288 scores are equal, so its eight are the eight largest biases
    (f32, as a checkpoint holds them). Returns the weights and the plain router
    [288, HIDDEN] bf16."""
    from msgspec.structs import replace

    from sgl_amd_mono.glm53_flash.gfx942.packing import pack_bf16

    col = int(a[0].float().abs().argmax())
    assert abs(float(a[0, col])) >= 0.5, float(a[0, col])
    w = torch.zeros(N_EXPERTS, HIDDEN, device=device)
    w[:, col] = -ZERO_GAIN if float(a[0, col]) > 0 else ZERO_GAIN
    w = w.bfloat16()
    bias = _checkpoint_bias(_gen(13, device), N_EXPERTS, BIAS_RANGES[0], device)
    return replace(ffn, w_r=pack_bf16(w), bias=bias), w


def ffn_input(rt, rows: int) -> torch.Tensor:
    """The launch's own RMSNorm'd FFN input rows (bf16), from its scratch."""
    a = rt.scratch[rt.sc["a"] :].view(torch.int32)[: rows * HIDDEN : 2]
    return a.contiguous().view(torch.bfloat16).view(rows, HIDDEN)


def stock_topk(x, w_r, bias):
    """SGLang's top-8 of the FFN input rows ``x``, best first, and their route
    weights: its own router for one group on AITER (``biased_grouped_topk``, where
    ``select_experts`` sends GLM-5.3-Flash's gate), given the gate's bf16 logits and
    the bias as the weights hold it. What it makes of the two dtypes is SGLang's to
    decide."""
    # SGLANG_USE_AITER is the recipe's variable (a server runs with it), not a switch
    # of this test: SGLang reads it once, when this module of its is imported. Set
    # here, in the check's own process (a rank under torchrun), it reaches no other
    # test
    os.environ.setdefault("SGLANG_USE_AITER", "1")
    from sglang.srt.layers.moe import topk as sglang_topk

    from sgl_amd_mono.glm53_flash.gfx942.config import ROUTE_SCALE, TOP_K

    if not sglang_topk._use_aiter:
        raise SystemExit("--check-routing: SGLang's router is not on AITER here")
    logits = (x.float() @ w_r.float().T).bfloat16()
    weights, ids = sglang_topk.biased_grouped_topk(
        x,
        logits,
        bias,
        TOP_K,
        True,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=ROUTE_SCALE,
    )
    return ids, weights


# the rules --check-routing's inputs must tell from SGLang's: (name, f32 logits, bias
# rounded to bf16, equal keys to the lower id)
OTHER_RULES = (
    ("lower-id ties", False, False, True),
    ("f32 logits", True, False, False),
    ("a bf16 bias", False, True, False),
)


def key_order(x, w_r, bias, f32_logits=False, bf16_bias=False, by_id=False):
    """Top-8 ids of f32(sigmoid(logits) + bias), best first. As SGLang's router has
    them: the logits rounded to bf16, every bit of an f32 bias, equal keys in AITER's
    lane order. ``f32_logits``: the logits unrounded; ``bf16_bias``: the bias rounded
    to bf16; ``by_id``: equal keys to the lower id."""
    from sgl_amd_mono.glm53_flash.gfx942.config import TOP_K
    from sgl_amd_mono.glm53_flash.gfx942.kernel import tie_rank

    logits, b = x.float() @ w_r.float().T, bias.float()
    if not f32_logits:
        logits = logits.bfloat16().float()
    if bf16_bias:
        b = b.bfloat16().float()
    keys = torch.sigmoid(logits) + b
    ids = torch.arange(N_EXPERTS, device=x.device)
    if by_id:
        rank = ids
    else:
        rank = torch.tensor([tie_rank(e) for e in range(N_EXPERTS)], device=x.device)
    by_rank = torch.argsort(rank)
    order = torch.argsort(-keys[:, by_rank], dim=-1, stable=True)
    return by_rank[order][:, :TOP_K].int()


def check_routing(args, rank, tp, group, device) -> bool:
    """FFN launches on three routers: the launch's top-8 (order included) equals
    SGLang's router's on the launch's own FFN input and its route weights are
    SGLang's bits, every draw. The inputs tell SGLang's rule from the
    others (negative controls): on keys that tie (``tie_router``) lower-id ties and
    f32 logits pick other experts or another order; on biases as a checkpoint holds
    them (``bias_router``, one router a range of BIAS_RANGES) a bias rounded to bf16
    changes one of the 8 experts in BF16_BIAS_SHARE of the rows or more. Then rows
    whose eight scores are all 0 (``zero_score_router``: every logit of the row far
    below -87.34): SGLang's router gives such a row weights of 0, and the launch's
    are those 0s, not the NaN of 0 x (1 / 0)."""
    from sgl_amd_mono.glm53_flash.gfx942.kernel import FlashBuild
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashLayerOp, FlashRuntime

    key = FlashBuild(
        rows=args.rows,
        tp=tp,
        launches_per_step=1,
        **moe_key(tp, args.rows),
        expert_fp8=True,
        stop=False,
    )
    base = ffn_weights(rank, tp, device)
    rt = FlashRuntime(key, rank, group, device)
    rt.set_deadline(args.deadline)
    op = FlashLayerOp(rt, base, 0)
    ok = True
    routers = [("ties", tie_router(base, device), 3)]
    for lo, hi in BIAS_RANGES:
        routers.append(
            (f"biases {lo} to {hi}", bias_router(base, device, (lo, hi)), 10)
        )
    for name, (weights, w_r), draws in routers:
        op.w = weights
        # per other rule: the rows it would order differently, and of them the rows
        # where it would pick another expert
        differ, rows = {rule[0]: [0, 0] for rule in OTHER_RULES}, 0
        for draw in range(draws):
            g = _gen(20 + draw, device)
            x = torch.randn(args.rows, HIDDEN, generator=g, device=device).bfloat16()
            _, res, post, comb = layer_inputs(args.rows, device)
            op.launch(x / tp, res, post, comb)
            rt.advance_step()
            torch.cuda.synchronize()
            a = ffn_input(rt, args.rows)
            sel, prob = moe_slots(rt, args.rows)
            got, got_w = sel[:, 1:], prob[:, 1:]
            ids, ref_w = stock_topk(a, w_r, weights.bias)
            same = torch.equal(got, ids)
            off = (got_w - ref_w).abs()
            bits = _same_bytes(got_w, ref_w)
            print(
                f"rank {rank} {name} draw {draw}: top-8 == SGLang's router {same}, "
                f"route weights its bits {bits} ("
                f"{int((got_w == ref_w).sum())}/{got_w.numel()} the same bits, the "
                f"largest relative difference "
                f"{float((off / ref_w.abs().clamp_min(1e-30)).max()):.3g})",
                flush=True,
            )
            ok = ok and same and bits
            for rule, *how in OTHER_RULES:
                other = key_order(a, w_r, weights.bias, *how)
                differ[rule][0] += int((got != other).any(-1).sum())
                differ[rule][1] += int(
                    (got.sort(-1).values != other.sort(-1).values).any(-1).sum()
                )
            rows += args.rows
        if name == "ties":
            told = differ["lower-id ties"][0] > 0 and differ["f32 logits"][0] > 0
            need = "lower-id ties and f32 logits differ"
        else:
            told = differ["a bf16 bias"][1] >= BF16_BIAS_SHARE * rows
            need = f"a bf16 bias changes an expert in {BF16_BIAS_SHARE:.0%} of the rows"
        print(
            f"rank {rank} {name}: of {rows} rows, "
            + ", ".join(
                f"{rule} would differ in {n} ({m} with another expert)"
                for rule, (n, m) in differ.items()
            )
            + f"; {need}: {told}",
            flush=True,
        )
        ok = ok and told
    # rows without a score. The FFN input does not depend on the router: it is read
    # from a first launch, the router is made from it, and the launch runs again on
    # the same inputs
    last = routers[-1][1][0]
    for draw in range(ZERO_DRAWS):
        g = _gen(40 + draw, device)
        x = torch.randn(args.rows, HIDDEN, generator=g, device=device).bfloat16()
        _, res, post, comb = layer_inputs(args.rows, device)
        op.w = last
        op.launch(x / tp, res, post, comb)
        rt.advance_step()
        torch.cuda.synchronize()
        first = ffn_input(rt, args.rows).clone()
        weights, w_r = zero_score_router(base, device, first)
        op.w = weights
        op.launch(x / tp, res, post, comb)
        rt.advance_step()
        torch.cuda.synchronize()
        a = ffn_input(rt, args.rows)
        sel, prob = moe_slots(rt, args.rows)
        got, got_w = sel[:, 1:], prob[:, 1:]
        ids, ref_w = stock_topk(a, w_r, weights.bias)
        # the rows SGLang's router leaves without a weight, read from its weights:
        # row 0 by the router's making, and any other row whose value in that column
        # has row 0's sign and is large enough for its logits to be below -87.34
        zero = (ref_w == 0).all(-1)
        same = torch.equal(got, ids) and torch.equal(a, first)
        finite = bool(torch.isfinite(got_w).all())
        zeros = finite and bool((got_w[zero] == 0).all())
        bits = _same_bytes(got_w[~zero], ref_w[~zero])
        print(
            f"rank {rank} zero scores draw {draw}: {int(zero.sum())} of {args.rows} "
            f"rows have no score in SGLang's router (row 0 among them "
            f"{bool(zero[0])}); top-8 == SGLang's router {same}; the launch's route "
            f"weights are finite {finite}, 0 on those rows {zeros}, SGLang's bits on "
            f"the other rows {bits}",
            flush=True,
        )
        ok = ok and bool(zero[0]) and same and zeros and bits
    rt.close()
    return ok


KINDS = ("ffn", "kda", "dense", "embed", "head")


def build(args, kind, rank, tp, group, device, layers=1, shuffled=False):
    """A runtime of ``kind`` at ``args.rows`` rows, ``layers`` launches a step: each
    layer's op and its launch arguments (its own state), the tensors those launches
    write, and the step's input. An ``embed`` step has ``args.step_rows`` rows
    (default: the width)."""
    from sgl_amd_mono.glm53_flash.gfx942.kernel import FlashBuild
    from sgl_amd_mono.glm53_flash.gfx942.runner import (
        FlashHeadOp,
        FlashLayerOp,
        FlashRuntime,
    )

    kda = kind in ("kda", "dense", "embed")
    dense = kind in ("dense", "embed")
    moe = not dense and kind != "head"
    key = FlashBuild(
        rows=args.rows,
        tp=tp,
        launches_per_step=layers,
        **(moe_key(tp, args.rows) if moe else dict(inter=GLOBAL_INTER // tp)),
        kda=kda,
        dense=dense,
        dense_shuffled=shuffled and dense,
        tokens=kind == "embed",
        head=kind == "head",
        expert_fp8=moe,
        stop=False,
    )
    rt = FlashRuntime(key, rank, group, device)
    rt.set_deadline(args.deadline)
    x, res, post, comb = layer_inputs(args.rows, device)
    if kind == "head":
        w = head_weights(rank, tp, device)
        ops = [FlashHeadOp(rt, w, n) for n in range(layers)]
        return rt, [(op, {}) for op in ops], [], (x, res, post, comb)
    ffn = dense_weights(rank, tp, device, shuffled) if dense else None
    ffn = ffn or ffn_weights(rank, tp, device)
    attn = kda_weights(rank, tp, device) if kda else None
    emb = embedding(rank, tp, device)[0] if kind == "embed" else None
    if kind == "ffn":
        x = x / tp  # the FFN launch takes this rank's unreduced attention share
    if kind == "embed":
        x, res = torch.zeros_like(x), torch.zeros_like(res)
        post, comb = torch.ones_like(post), torch.zeros_like(comb)
    launches, held = [], []
    valid = args.rows - args.pad_rows
    for n in range(layers):
        op = FlashLayerOp(
            rt,
            ffn,
            n,
            kda=attn if kda else None,
            embedding=emb,
        )
        kw = {}
        if kda:
            state, idx = kda_state(args.rows, tp, device)
            idx[valid:] = 0  # not positive: a pad row
            kw = {"state": state, "state_idx": idx}
            held += [state.conv_state, state.rec_state]
        if kind == "embed":
            step = step_inputs(args.step_rows or args.rows, args.rows, tp, device)
            kw["step"] = step
            kw["state_idx"] = idx[: step["ids"].shape[0]].clone()
            held += [step["slots"], step["rows"]]
        launches.append((op, kw))
    return rt, launches, held, (x, res, post, comb)


def run_step(kind, launches, ins):
    """One step: the launches in order, each on the previous one's outputs (the FFN
    and the tail launches each on the step's input)."""
    h = ins
    for op, kw in launches:
        if kind in ("ffn", "head"):
            h = op.launch(*ins, **kw)
        else:
            h = op.launch(*h, **kw)
    return h if isinstance(h, tuple) else (h,)


def _verify_replay_step(args, rank, tp, group, device):
    """``check_replays``' step with ``--verify`` L: one verify launch of ``--kind``
    (``kda``, ``dense``; ``embed``: the launch from the step's tokens) at ``--rows``
    rows, whole requests of L rows. Returns (the runtime, [(op, launch arguments)],
    the tensors the launch writes, the committed state it must leave as it is, the
    inputs)."""
    kind, W, L = args.kind, args.rows, args.verify
    if args.layers != 1 or args.pad_rows or W % L:
        raise SystemExit(
            "--replays --verify L takes one launch of whole requests: no --layers, "
            "no --pad-rows"
        )
    U = W // L
    if kind != "embed":
        rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
        ins, kw, held = _unit_args(kind, W, L, tp, device, list(range(U)))
        state = kw["state"]
        return rt, [(op, kw)], held, [state.conv_state, state.rec_state], ins
    n = args.step_rows or W
    if n % L or not 0 < n <= W:
        raise SystemExit("--replays --verify L takes whole requests of L rows")
    emb, _ = embedding(rank, tp, device)
    rt, op = _dense_verify_runtime(args, W, L, emb, rank, tp, group, device)
    state = _verify_scratch(kda_state(U, tp, device)[0], U, L, tp, device)
    step = step_inputs(n, W, tp, device)
    # a request's committed state slot, for each of its rows
    idx = torch.arange(1, n // L + 1, dtype=torch.int32, device=device)
    kw = {
        "state": state,
        "state_idx": idx.repeat_interleave(L).contiguous(),
        "step": step,
    }
    # layer 0's input besides its tokens (``check_embed_verify``)
    ins = (
        torch.zeros(W, HIDDEN, dtype=torch.bfloat16, device=device),
        torch.zeros(W, HC_MULT, HIDDEN, dtype=torch.bfloat16, device=device),
        torch.ones(W, HC_MULT, 1, dtype=torch.float32, device=device),
        torch.zeros(W, HC_MULT, HC_MULT, dtype=torch.float32, device=device),
    )
    held = [state.inter_rec, state.inter_conv, step["slots"], step["rows"]]
    return rt, [(op, kw)], held, [state.conv_state, state.rec_state], ins


def check_replays(args, rank, tp, group, device) -> bool:
    """A step captured in a graph after an eager step, then ``--replays`` replays of
    it, each on inputs of its own, drawn into the tensors the graph captured (a
    launch from the tokens gets other tokens). First an eager step on each replay's
    inputs makes what that replay must give, and one more runs on inputs of no
    replay; then the replays run one after the other, each from the same state, with
    the tensors the step writes as they were before it and the runtime's output
    buffers overwritten (NaN). So a replay that launched nothing, or read the inputs
    of the capture, shows, and what a replay finds in the runtime's buffers was left
    by a step on other inputs, not by an eager step on its own. Its outputs and
    writes are the eager step's bytes, other inputs give another output, no error
    word is set and every rank has the same output. A replay that differs is counted
    and the replays go on: every rank runs the same steps.

    Without ``--verify``: ``--layers`` launches of one kind on one runtime (each
    layer its own state, inputs chained; a step of tails runs them back to back, each
    on the step's input, into the runtime's one logits buffer). With ``--verify`` L
    (``kda``, ``dense``, ``embed``): one verify launch of L rows a request, a
    (request, head) shared out as ``--kda-parts`` says; its verify scratch is the
    writes, and the committed state is as it was after the last replay.
    ``--shuffled`` (``dense``, ``embed``, with ``--verify``): on AITER-shuffled dense
    FP8, the layout a server's dense launches read."""
    kind, W = args.kind, args.rows
    verify = args.verify > 1
    if verify and kind not in ("kda", "dense", "embed"):
        raise SystemExit("--replays --verify L takes --kind kda, dense or embed")
    if verify:
        rt, launches, held, committed, ins = _verify_replay_step(
            args, rank, tp, group, device
        )
    else:
        rt, launches, held, ins = build(
            args, kind, rank, tp, group, device, args.layers
        )
        committed = []
    saved = [t.clone() for t in held]
    kept = [t.clone() for t in committed]
    buffers = [rt.logits] if rt.logits is not None else [t for o in rt.outs for t in o]

    def restore():
        for t, v in zip(held, saved):
            t.copy_(v)

    def step():
        out = run_step(kind, launches, ins)
        rt.advance_step()
        return out

    def redraw(n):
        """Replay ``n``'s inputs, in place: the step's tokens, or its layer inputs."""
        if kind == "embed":
            ids = launches[0][1]["step"]["ids"]
            g = _gen(500 + n, device)
            ids.copy_(
                torch.randint(0, tp * EMBED_ROWS, ids.shape, generator=g, device=device)
            )
            return
        for i, (t, v) in enumerate(zip(ins, layer_inputs(W, device, seed=500 + n))):
            # the FFN launch takes this rank's unreduced attention share
            t.copy_(v / tp if kind == "ffn" and i == 0 else v)

    # eager first: the launch loads its code outside the capture
    step()
    torch.cuda.synchronize()
    fits = resident(rt, rank)
    restore()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = step()

    def eager(n):
        """An eager step on replay ``n``'s inputs from the saved state: clones of
        its outputs and of what it wrote."""
        redraw(n)
        restore()
        torch.cuda.synchronize()
        # the ranks start a step together (a launch waits on its peers)
        dist.barrier(group=group)
        out = [t.clone() for t in step()]
        torch.cuda.synchronize()
        return out, [t.clone() for t in held]

    # every replay's eager step first, and after them a step on inputs of no replay:
    # what a replay then finds in the runtime's buffers was left by a step on other
    # inputs, so a replay that left a stage out cannot pass on its own answer
    wants = [eager(n) for n in range(args.replays)]
    firsts = [out[0] for out, _ in wants] + [eager(args.replays)[0][0]]
    # other inputs give another output
    moved = all(not _same_bytes(a, b) for a, b in zip(firsts, firsts[1:]))
    differ, times = [], []
    for n, (want, want_held) in enumerate(wants):
        redraw(n)
        restore()
        for t in buffers:
            t.fill_(float("nan"))
        torch.cuda.synchronize()
        # the ranks start a replay together
        dist.barrier(group=group)
        t0 = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        same = all(_same_bytes(a, b) for a, b in zip(got, want)) and all(
            _same_bytes(a, b) for a, b in zip(held, want_held)
        )
        if not same:
            differ.append(n)
    words = _error_words(rt)
    untouched = all(_same_bytes(a, b) for a, b in zip(committed, kept))
    xs = [None] * tp
    dist.all_gather_object(xs, got[0].cpu())
    agree = all(_same_bytes(xs[0], t) for t in xs)
    what = (
        f"a {kind} verify launch of {args.verify} rows a request"
        if verify
        else f"{args.layers} {kind} launches"
    )
    print(
        f"rank {rank}: {args.replays} replays of {what}, each on inputs of its own, "
        f"equal the eager step {not differ}"
        f"{f' (not: replays {differ[:8]})' if differ else ''}; other inputs give "
        f"another output {moved}; "
        f"{f'the committed state untouched {untouched}; ' if verify else ''}"
        f"error words {words}, ranks agree {agree}",
        flush=True,
    )
    # a diagnostic, not a measurement: random weights, the ranks start a replay
    # within the barrier's skew of each other. A rank's time holds its waits for the
    # other ranks' partial rows: the step is as long as its slowest rank's work
    us = sorted(1e6 * t / args.layers for t in times)
    if us:
        print(
            f"rank {rank}: a replay took {us[len(us) // 2]:.0f} us a launch (median "
            f"of {len(us)}; fastest {us[0]:.0f}, slowest {us[-1]:.0f})",
            flush=True,
        )
    rt.close()
    return fits and not differ and moved and untouched and not any(words) and agree


def timeline_step(args, rank, tp, group, device, timeline: bool):
    """A step of ``--layers`` launches of ``--kind`` on one runtime, in the form a
    server builds them: ``--verify`` L rows a request (``kda``, ``dense``, ``embed``),
    the dense FP8 in AITER's layout, a failed wait stops the launch; built with
    ``FlashBuild.timeline`` (or without, for the launch's time alone). Each layer has
    its own random weights and state (``--shared-weights``: one set for all of them),
    so a replay reads every layer's weights from memory it has not touched since the
    replay before. ``--twin``: every request of a verify step is the first one, rows
    and state, so the step routes each request as the one-request step does (a row's
    result does not depend on the other rows or on the width); ``--pool`` P: the
    routing keeps to P experts (``pooled``). Returns (the runtime, the step
    function)."""
    global SEED_SHIFT
    from msgspec.structs import replace

    from sgl_amd_mono.glm53_flash.gfx942.config import KDA_DIM, KDA_HEADS, KDA_PROJ
    from sgl_amd_mono.glm53_flash.gfx942.kernel import FlashBuild
    from sgl_amd_mono.glm53_flash.gfx942.runner import (
        FlashHeadOp,
        FlashLayerOp,
        FlashRuntime,
    )

    kind, W, layers = args.kind, args.rows, args.layers
    kda = kind in ("kda", "dense", "embed")
    dense, head = kind in ("dense", "embed"), kind == "head"
    moe = not dense and not head
    L = max(args.verify, 1) if kda else 1
    U = W // L
    key = FlashBuild(
        rows=W,
        tp=tp,
        launches_per_step=layers,
        **(moe_key(tp, W) if moe else dict(inter=GLOBAL_INTER // tp)),
        kda=kda,
        dense=dense,
        dense_shuffled=dense,
        tokens=kind == "embed",
        head=head,
        verify=L,
        kda_parts=args.kda_parts,
        expert_fp8=moe,
        stop=not args.no_stop,
        timeline=timeline,
    )
    rt = FlashRuntime(key, rank, group, device)
    rt.set_deadline(args.deadline)
    P, H, D = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
    twin = args.twin and U > 1
    x, res, post, comb = layer_inputs(L if twin else W, device)
    if twin:  # every request the first one's rows
        x, res, post, comb = (
            t.repeat(U, *([1] * (t.dim() - 1))) for t in (x, res, post, comb)
        )
    if kind == "ffn":
        x = x / tp  # the FFN launch takes this rank's unreduced attention share
    ins = (x, res, post, comb)
    # layer 0's input besides its tokens: every stream a copy of the embedding row
    entry = (
        torch.zeros_like(x),
        torch.zeros_like(res),
        torch.ones_like(post),
        torch.zeros_like(comb),
    )
    launches, shared = [], None
    for n in range(layers):
        SEED_SHIFT = 0 if args.shared_weights else 100000 * (n + 1)
        if shared is None or not args.shared_weights:
            if head:
                shared = (head_weights(rank, tp, device), None, None)
            else:
                shared = (
                    dense_weights(rank, tp, device, True)
                    if dense
                    else pooled(ffn_weights(rank, tp, device), args.pool, tp),
                    kda_weights(rank, tp, device) if kda else None,
                    embedding(rank, tp, device)[0] if kind == "embed" else None,
                )
        ffn, attn, emb = shared
        SEED_SHIFT = 100000 * (n + 1)  # a layer's state is its own either way
        if head:
            launches.append((FlashHeadOp(rt, ffn, n), {}))
            continue
        kw = {}
        if kda:
            state, idx = kda_state(1 if twin else U if L > 1 else W, tp, device)
            if twin:  # every request's slot holds the first one's state
                conv, rec = state.conv_state, state.rec_state
                state = replace(
                    state,
                    conv_state=torch.cat(
                        [conv[:1], conv[1:2].repeat(U, 1, 1), conv[2:]]
                    ),
                    rec_state=torch.cat(
                        [rec[:1], rec[1:2].repeat(U, 1, 1, 1), rec[2:]]
                    ),
                )
            if L > 1:
                idx = torch.zeros(W, dtype=torch.int32, device=device)
                idx[: U * L] = torch.arange(
                    1, U + 1, dtype=torch.int32, device=device
                ).repeat_interleave(L)
                state = replace(
                    state,
                    inter_rec=torch.zeros(
                        U + 1, L, H, D, D, dtype=torch.float32, device=device
                    ),
                    inter_conv=torch.zeros(
                        U + 1, L, 3, 3 * P, dtype=torch.bfloat16, device=device
                    ),
                )
            kw = {"state": state, "state_idx": idx}
        if kind == "embed":
            kw["step"] = step_inputs(U * L, W, tp, device)
            kw["state_idx"] = kw["state_idx"][: U * L].clone()
        launches.append((FlashLayerOp(rt, ffn, n, kda=attn, embedding=emb), kw))
    SEED_SHIFT = 0

    def step():
        h = ins
        for op, kw in launches:
            if kind == "embed":
                out = op.launch(*entry, **kw)
            elif kind in ("ffn", "head"):
                out = op.launch(*ins, **kw)
            else:
                out = h = op.launch(*h, **kw)
        rt.advance_step()
        return out if isinstance(out, tuple) else (out,)

    return rt, step


def check_timeline(args, rank, tp, group, device) -> bool:
    """``--timeline N``: a step of ``--layers`` launches (``timeline_step``) runs
    eagerly, is captured as a graph and replayed N times after ``--warm`` replays.
    After each replay this rank reads the marks its CTAs stored and, at the end,
    prints the reduced table (``timeline_gfx942.reduce``) over the launches of every
    layer but the step's first (the ranks start a replay within the barrier's skew of
    each other, which the first launch's waits on its peers absorb), the first
    layer's length apart, and the replay's time a launch; rank 0 then prints the
    stage spans of every rank side by side. ``--timeline-off``: the step without the
    marks, for the replay's time a launch alone. ``--timeline-out PREFIX`` saves the
    marks (``PREFIX.rank<r>.pt``). The check passes when no error word is set and
    every CTA took the launch's last mark (``timeline_gfx942.took_end``: a row the
    launch did not store reads 0 and fails), and its marks in the kernel's order,
    in every launch."""
    import statistics

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import timeline_gfx942 as tlx

    from sgl_amd_mono.common.stamps import TL_POINTS
    from sgl_amd_mono.glm53_flash.gfx942.layout import TL_MARKS
    from sgl_amd_mono.glm53_flash.gfx942.tiles import BLOCKS

    # this check comes first in the table of checks: say so, rather than run without
    # what another flag asks for. Every other check of the table (``--verify`` here
    # says which launch is timed), and the options that only other checks read
    others = [n for n, _ in CHECKS if n not in ("timeline", "verify")]
    others += ["writes", "pad_rows", "step_rows"]
    asked = ["--" + n.replace("_", "-") for n in others if getattr(args, n)]
    if args.act_gain != 1.0:
        asked.append("--act-gain")
    if asked:
        raise SystemExit(f"--timeline times a step and runs no other check: {asked}")
    kda = args.kind in ("kda", "dense", "embed")
    if args.verify > 1 and (not kda or args.rows % args.verify):
        raise SystemExit(
            "--timeline --verify L takes --kind kda, dense or embed and whole requests"
        )
    if args.twin and (args.kind not in ("kda", "dense") or args.verify < 2):
        raise SystemExit("--twin takes --kind kda or dense and --verify L")
    moe = args.kind in ("kda", "ffn")
    if args.pool and (not moe or args.pool % tp or not 8 <= args.pool <= N_EXPERTS):
        raise SystemExit("--pool P takes a MoE launch and tp | P, 8 <= P <= 288")
    on = not args.timeline_off
    layers, L = args.layers, max(args.verify, 1) if kda else 1
    rt, step = timeline_step(args, rank, tp, group, device, on)

    def marks():
        """The last step's marks: int64 [layers, CTAs, TL_POINTS]."""
        at, n = rt.sc["timeline"], layers * BLOCKS * TL_POINTS * 8
        return rt.scratch[at : at + n].view(torch.int64).view(layers, BLOCKS, TL_POINTS)

    out = step()  # eager first: each launch loads its code outside the capture
    torch.cuda.synchronize()
    fits = resident(rt, rank)  # the launch is compiled by now
    finite = bool(torch.isfinite(out[0].float()).all())
    dist.barrier(group=group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for _ in range(args.warm):
        graph.replay()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    ticks, per_launch = [], []
    for _ in range(args.timeline):
        dist.barrier(group=group)
        begin.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        per_launch.append(begin.elapsed_time(end) * 1e3 / layers)
        if on:
            ticks.append(marks().cpu().clone())
    words = _error_words(rt)
    replay = statistics.median(per_launch)
    what = (
        f"{args.kind}, {args.rows} rows, verify {L}, tp {tp}"
        f"{', expert parallel' if EP else ''}{', expert-major' if MAJOR else ''}, "
        f"{layers} launches a step, "
        f"{'one set of weights' if args.shared_weights else 'weights a layer'}"
        f"{', every request the first' if args.twin else ''}"
        f"{f', a head over {args.kda_parts} CTAs' if 'kda_o' in rt.sc else ''}"
        f"{f', a pool of {args.pool} experts' if args.pool else ''}"
    )
    if moe:
        # what the step's last launch routed, as its scratch holds it: how many
        # experts a rank read (the launch's length follows the busiest rank's)
        sel = moe_slots(rt, args.rows)[0][:, 1:].cpu()
        owner = sel // (N_EXPERTS // tp)
        per = [
            (int((owner == r).sum()), len(set(sel[owner == r].tolist())))
            for r in range(tp)
        ]
        print(
            f"rank {rank}: the step's last launch routed its {args.rows} rows to "
            f"{len(set(sel.flatten().tolist()))} experts; (pairs, experts) a rank: "
            f"{per}",
            flush=True,
        )
    print(
        f"rank {rank}: {what}: a replay took {replay:.1f} us a launch (median of "
        f"{len(per_launch)}; fastest {min(per_launch):.1f}, slowest "
        f"{max(per_launch):.1f}), marks {'on' if on else 'off'}; error words {words}; "
        f"the eager step's output finite {finite}",
        flush=True,
    )
    ok = fits and not any(words)
    summary = dict(rank=rank, replay=replay, clean=not any(words))
    if on:
        ticks = torch.stack(ticks)  # [replays, layers, CTAs, TL_POINTS]
        names = TL_MARKS
        took_end = tlx.took_end(ticks, names)
        # a decode launch of 2 rows or fewer runs o_proj inside its kda task
        in_order = tlx.ordered(ticks, names) or (kda and L == 1 and args.rows <= 2)
        ok = ok and took_end and in_order
        body = ticks[:, 1:] if layers > 1 else ticks
        rows = tlx.reduce(body, names)
        ln = tlx.lengths(body, names)
        first = tlx.lengths(ticks[:, :1], names)
        # a rank's lines carry its number: four ranks write to one log
        table = "\n".join(
            f"rank {rank} | {line}" for line in tlx.table(rows).split("\n")
        )
        print(
            f"rank {rank}: {ln.numel()} launches"
            f"{' (every layer but the first of each replay)' if layers > 1 else ''}: "
            f"first entry to last end, median {float(ln.median()):.1f} us (fastest "
            f"{float(ln.min()):.1f}, slowest {float(ln.max()):.1f}); the step's first "
            f"launch {float(first.median()):.1f} us; every CTA took the last mark "
            f"{took_end}, its marks in order {in_order}\n{table}",
            flush=True,
        )
        summary.update(spans=tlx.spans(rows), length=float(ln.median()))
        if args.timeline_out:
            os.makedirs(os.path.dirname(args.timeline_out) or ".", exist_ok=True)
            torch.save(
                dict(
                    what=f"rank {rank}: {what}",
                    marks=list(names),
                    ticks=tlx.pack(ticks, names),
                    replay_us_per_launch=per_launch,
                ),
                f"{args.timeline_out}.rank{rank}.pt",
            )
    got = [None] * tp
    dist.all_gather_object(got, summary, group=group)
    if rank == 0 and on:
        names = [n for n in TL_MARKS if any(n in g["spans"] for g in got)]
        lines = [
            f"{'stage span, us':14s} " + " ".join(f"rank {g['rank']:<3d}" for g in got)
        ]
        for n in names:
            lines.append(
                f"{n:14s} "
                + " ".join(f"{g['spans'].get(n) or float('nan'):8.1f}" for g in got)
            )
        lines.append(f"{'launch':14s} " + " ".join(f"{g['length']:8.1f}" for g in got))
        lines.append(
            f"{'replay/launch':14s} " + " ".join(f"{g['replay']:8.1f}" for g in got)
        )
        print("\n".join(lines), flush=True)
    del graph
    dist.barrier(group=group)
    rt.close()
    return ok and all(g["clean"] for g in got)


def _dequant(w, s, shuffled: bool) -> torch.Tensor:
    """A block-FP8 weight (row-major or AITER (16, 16)-shuffled) in f32."""
    n, k = w.shape
    if shuffled:
        w = w.view(torch.uint8).reshape(n // 16, k // 32, 2, 16, 16)
        w = w.permute(0, 3, 1, 2, 4).reshape(n, k).view(FP8)
    return w.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)


def _rel(a, b) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


# The shared expert's FP8 mid against the one SGLang's own two kernels make of the
# same FP8 input rows (``check_act``): the launch's arithmetic is theirs, and the
# order of its gate and up sums is not the GEMM's, which moves the bf16 rounding of
# about one sum in 8,000 and with it a byte in 50,000 or so. The share of bytes that
# may differ, and the distance between the two mids as their bytes and scales give
# them: about ten times the largest this check measured on MI300X at 6 and 12 rows.
# The largest of both come where the largest value of a block is one of those sums,
# so that the block's scale moves (about 13 bytes at once). Hold them on 100
# launches or more.
SHARED_MID_BYTES = 5e-4
SHARED_MID_REL = 2.5e-3
# The same comparison before the quantization, on the f32 mids. Two f32 values are a
# rounding apart when at most this many f32 values lie between them: an arithmetic
# that is the kernel's but for a rounding (a reciprocal for the division, another
# exp2) is a few steps off, a gate or up sum one bf16 value off hundreds or more.
SHARED_MID_NEAR_STEPS = 16
# A value further apart is the formula's with the gate, the up or both one bf16 value
# off, or sits where a gate or up sum is next to zero: there the bf16 values lie
# closer together than two orders of summing differ, the sum is several of them off
# and both mids are next to zero. Next to zero: a sum at most this times the rms of
# its row's gate | up, and both mids at most twice the SwiGLU limit times that. Ten
# times the largest such sum the same runs measured, as a share of its row's rms.
SHARED_MID_TINY = 2.5e-4


def check_dense(args, rank, tp, group, device) -> bool:
    """A dense launch's MLP output against an f32 MLP (dequantized weights, the
    clamped SwiGLU) on the launch's own FFN input, summed over the ranks: as one
    value within the spec's ``dense.x_vs_fp32.rel`` (read from ``NUMERICS``; the
    distance is the package's, as its check mode takes it), and every row within
    ``bounds_gfx942.DENSE_X_ROW_REL``. With one rank's down scales doubled the
    launch must fail the spec's bound (negative control)."""
    import bounds_gfx942 as bounds
    import msgspec

    from sgl_amd_mono.glm53_flash.check import _by_row, _metrics
    from sgl_amd_mono.glm53_flash.gfx942.config import SWIGLU_LIMIT
    from sgl_amd_mono.glm53_flash.spec import NUMERICS

    bound = NUMERICS.bounds["dense.x_vs_fp32.rel"]
    torch.backends.cuda.matmul.allow_tf32 = False
    results, rows = [], []
    for control in (False, True):
        rt, launches, _, ins = build(args, "dense", rank, tp, group, device)
        op, kw = launches[0]
        w = op.w
        if control and rank == 0:
            op.w = msgspec.structs.replace(w, s_dn=w.s_dn * 2)
        out = op.launch(*ins, **kw)
        torch.cuda.synchronize()
        a = ffn_input(rt, args.rows).float()
        gate, up = (a @ _dequant(w.w_ug, w.s_ug, w.shuffled).T).chunk(2, -1)
        mid = torch.nn.functional.silu(gate.clamp(max=SWIGLU_LIMIT))
        mid = mid * up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        x32 = mid @ _dequant(w.w_dn, w.s_dn, w.shuffled).T
        dist.all_reduce(x32)
        valid = args.rows - args.pad_rows
        results.append(_metrics(out[0][:valid], x32[:valid])["rel"])
        if not control:
            rows = _by_row(out[0][:valid], x32[:valid], valid)
        rt.close()
    ok = results[0] <= bound < results[1]
    print(
        f"rank {rank}: dense x vs f32 MLP rel {results[0]:.3e} (the spec's bound "
        f"{bound}); one rank's down scales x2: {results[1]:.3e} (caught "
        f"{results[1] > bound})",
        flush=True,
    )
    held = bounds.judge_rows(
        f"rank {rank}: dense at {args.rows} rows",
        "the MLP output against an f32 MLP, a row's relative L2",
        rows,
        bounds.DENSE_X_ROW_REL,
    )
    return ok and held


def moe_slots(rt, rows: int):
    """The launch's slots a row: expert ids [rows, 9] (slot 0 the shared expert)
    and their route weights (f32, 1 for the shared expert)."""
    from sgl_amd_mono.glm53_flash.gfx942.config import MOE_SLOTS

    def words(name):
        w = rt.scratch[rt.sc[name] :].view(torch.int32)[: 2 * rows * MOE_SLOTS : 2]
        return w.contiguous().view(rows, MOE_SLOTS)

    return words("sel"), words("prob").view(torch.float32)


def _act_fp8(x):
    """``x`` [..., K] through the launch's FP8 activation quantization, SGLang's on
    gfx942 (AITER's per_1x128): one f32 scale a 128, the block's largest magnitude (at
    least ACT_FLOOR) times f32(1 / 240); a value times 1 / scale to the nearest FNUZ
    value; back in f32."""
    b = x.float().reshape(*x.shape[:-1], -1, ACT_BLOCK)
    c = torch.tensor(1.0 / ACT_MAX, dtype=torch.float32, device=x.device)
    scale = b.abs().amax(-1, keepdim=True).clamp_min(ACT_FLOOR) * c
    # the block's maximum is within an f32 rounding of ACT_MAX: the cast's range
    q = (b * (1.0 / scale)).clamp(-ACT_MAX, ACT_MAX).to(FP8).float()
    return (q * scale).reshape(x.shape)


def _served_fp8(x):
    """``x`` [..., K] through the FP8 quantization inside AITER's fused clamp + SiLU +
    multiply, which makes the shared expert's mid on a server: one f32 scale a 128, the
    block's largest magnitude (at least ACT_FLOOR) over 240; back in f32."""
    b = x.float().reshape(*x.shape[:-1], -1, ACT_BLOCK)
    # a tensor divisor: by a Python scalar torch multiplies by its reciprocal on a card,
    # which is per_1x128's scale and not this kernel's
    top = torch.tensor(ACT_MAX, dtype=torch.float32, device=x.device)
    scale = b.abs().amax(-1, keepdim=True).clamp_min(ACT_FLOOR) / top
    q = (b * (1.0 / scale)).clamp(-ACT_MAX, ACT_MAX).to(FP8).float()
    return (q * scale).reshape(x.shape)


def _mid_ref(a, w_ug, s_ug, quant: bool, served: bool = False):
    """An expert's mid in f32 on rows ``a``: the clamped SwiGLU of gate | up (its
    (16, 16)-shuffled block-FP8 tensor); with ``quant`` on the FP8-quantized input and
    rounded to bf16, as the launch publishes a routed slot's. ``served``: as a
    server's two kernels make the shared expert's, and the launch with them
    (``check_act``): gate | up rounded to bf16, as its GEMM writes them, and the
    product left in f32."""
    from sgl_amd_mono.glm53_flash.gfx942.config import SWIGLU_LIMIT

    x = _act_fp8(a) if quant else a
    gu = x @ _dequant(w_ug, s_ug, True).T
    if served:
        gu = gu.bfloat16().float()
    gate, up = gu.chunk(2, -1)
    if quant:
        _CLAMPED[0] += int((gate > SWIGLU_LIMIT).sum())
        _CLAMPED[1] += int((up.abs() > SWIGLU_LIMIT).sum())
        _CLAMPED[2] += gate.numel()
    mid = torch.nn.functional.silu(gate.clamp(max=SWIGLU_LIMIT))
    mid = mid * up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    return mid.bfloat16().float() if quant and not served else mid


def _mlp_ref(a, w_ug, s_ug, w_dn, s_dn, quant: bool, served: bool = False):
    """One block-FP8 expert (its gate | up and down tensors as this rank holds them,
    (16, 16)-shuffled) in f32 on rows ``a``: the clamped SwiGLU of gate | up, then
    down; with ``quant`` its input and its mid (rounded to bf16 first, as the launch
    publishes it) through the launch's FP8 quantization. ``served`` (with ``quant``):
    its mid as a server makes the shared expert's (``_mid_ref``, ``_served_fp8``)."""
    mid = _mid_ref(a, w_ug, s_ug, quant, served)
    if served:
        mid = _served_fp8(mid)
    elif quant:
        mid = _act_fp8(mid)
    return mid @ _dequant(w_dn, s_dn, True).T


def _expert_ref(a, w, e: int, quant: bool, served: bool = False):
    """Slot ``e`` of this rank's routed tensors (experts sliced by TP: the expert's
    slice, 288 the shared expert's) in f32 on rows ``a`` (``_mlp_ref``)."""
    return _mlp_ref(a, w.w_ug[e], w.s_ug[e], w.w_dn[e], w.s_dn[e], quant, served)


def _moe_ref(
    a, w, sel, prob, rank: int, tp: int, valid: int, quant: bool, served: bool = True
):
    """This rank's part of the f32 MoE on rows ``a`` with the launch's slots ``sel``
    and route weights ``prob`` (slot 0 the shared expert): experts sliced by TP, every
    slot's slice; under expert parallel the routed slots whose expert this rank holds
    (global ids rank * E .., its tensors' index the id less that) and its slice of
    the shared expert. The ranks' parts add up to the MoE. With ``quant`` the shared
    expert's mid is a server's (``_mid_ref``), as the launch makes it; ``served``
    False rounds it to bf16 before its quantization like a routed slot's, the other
    form a launch could take."""
    x32 = torch.zeros(a.shape[0], HIDDEN, device=a.device)
    E = N_EXPERTS // tp
    for s in range(valid):
        row = a[s : s + 1]
        for k in range(sel.shape[1]):
            e = int(sel[s, k])
            shared = served and quant and e == N_EXPERTS
            if not EP:
                x32[s] += prob[s, k] * _expert_ref(row, w, e, quant, shared)[0]
            elif e == N_EXPERTS:
                part = _mlp_ref(
                    row, w.w_sh_ug, w.s_sh_ug, w.w_sh_dn, w.s_sh_dn, quant, shared
                )
                x32[s] += prob[s, k] * part[0]
            elif e // E == rank:
                x32[s] += prob[s, k] * _expert_ref(row, w, e - rank * E, quant)[0]
    return x32


def _experts_off_by_one(w):
    """``w`` with this rank's routed experts one place off (a negative control: a
    wrong index among a rank's experts). The FP8 tensors roll as bytes."""
    from msgspec.structs import replace

    def roll(t):
        if t.dtype == FP8:
            return t.view(torch.uint8).roll(1, 0).view(FP8)
        return t.roll(1, 0)

    return replace(
        w, w_ug=roll(w.w_ug), s_ug=roll(w.s_ug), w_dn=roll(w.w_dn), s_dn=roll(w.s_dn)
    )


def ep_route_plan(rows: int, tp: int) -> torch.Tensor:
    """The experts ``--ep --check-moe`` steers each row to, [rows, 8] global ids, with
    E = 288 / tp experts a rank: rows 0 .. tp - 1 take all 8 from one rank each (every
    other rank has none of that row); the next row 8 / tp from every rank, the ranks
    alternating; the next none from the first half of the ranks; the next the first
    and the last expert of every rank; the next row 0's experts again (two rows on
    the same experts); the rest random experts."""
    E = N_EXPERTS // tp
    g = torch.Generator().manual_seed(31)
    plan = []
    for s in range(rows):
        if s < tp:
            r = (3 * s) % tp if tp % 3 else s
            ids = [r * E + (7 * j + s) % E for j in range(8)]
        elif s == tp:
            ids = [r * E + 2 + j for j in range(8 // tp) for r in range(tp)]
        elif s == tp + 1:
            half = list(range(tp // 2, tp))
            ids = [r * E + E - 2 - j for j in range(8 // len(half)) for r in half]
        elif s == tp + 2:
            ids = [r * E + k for r in range(tp) for k in (0, E - 1)]
            ids = (ids + [E // 2 + j for j in range(8)])[:8]
        elif s == tp + 3:
            ids = plan[0][::-1]
        else:
            ids = torch.randperm(N_EXPERTS, generator=g)[:8].tolist()
        assert len(set(ids)) == 8, ids
        plan.append(ids)
    return torch.tensor(plan)


def steer_router(a: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
    """A router [288, HIDDEN] (bf16) whose logits on the FFN input rows ``a`` put
    row s's ``plan[s]`` experts first (logits 3 down to -0.5, every other expert
    -12): the least-norm solution of a @ W.T = logits, solved on the CPU in f64 (the
    same on every rank: the launches' FFN input is)."""
    a64 = a.double().cpu()
    y = torch.full((a.shape[0], N_EXPERTS), -12.0, dtype=torch.float64)
    for s in range(plan.shape[0]):
        y[s, plan[s]] = torch.linspace(3.0, -0.5, 8, dtype=torch.float64)
    w = y.T @ torch.linalg.solve(a64 @ a64.T, a64)
    return w.float().bfloat16().to(a.device)


def check_moe(args, rank, tp, group, device) -> bool:
    """A block-FP8 MoE launch against an f32 MoE (dequantized weights, the clamped
    SwiGLU, the input and mid through the launch's FP8 quantization) on the launch's
    own FFN input, slots and route weights, summed over the ranks: every row within
    ``bounds_gfx942.MOE_X_ROW_REL`` (the rows together are no farther than their
    farthest row); the reference's shared expert makes its mid as a server's two
    kernels do (``_mid_ref``), which ``--check-act`` holds the launch to byte by
    byte. Also printed: the distance to the unquantized f32 MoE, and to the
    FP8-input MoE whose shared expert's mid is rounded to bf16 before its
    quantization, with the distance between the two references. With one rank's
    routed down scales doubled, or the shared expert's up-row scales its gate rows',
    the launch must be past that bound (negative controls).

    With ``--ep`` (expert parallel) the launch first runs once for its FFN input,
    then on a router built for that input (``ep_route_plan``): the routing must be the
    plan's, every row's output is checked alone as well, and a third control gives
    one rank its experts one place off (a wrong index among a rank's experts)."""
    import bounds_gfx942 as bounds
    import msgspec

    torch.backends.cuda.matmul.allow_tf32 = False
    valid = args.rows - args.pad_rows
    results, plain, rows_rel, steered = [], None, [], True
    served, clamped = (0.0, 0.0), (0, 0, 0)
    digest = ""
    controls = (None, "down x2", "shared up scales")
    if EP:
        controls += ("experts off by one",)
    for control in controls:
        rt, launches, _, ins = build(args, "ffn", rank, tp, group, device)
        op, kw = launches[0]
        w = op.w
        if EP:
            from sgl_amd_mono.glm53_flash.gfx942.packing import pack_bf16

            op.launch(*ins, **kw)
            rt.advance_step()
            torch.cuda.synchronize()
            plan = ep_route_plan(args.rows, tp)
            router = steer_router(ffn_input(rt, args.rows).float(), plan)
            w = msgspec.structs.replace(w, w_r=pack_bf16(router))
            op.w = w
        if control == "down x2" and rank == 0:
            op.w = msgspec.structs.replace(w, s_dn=w.s_dn * 2)
        if control == "shared up scales":
            s = w.s_sh_ug.clone()
            half = s.shape[0] // 2
            s[half:] = s[:half]
            op.w = msgspec.structs.replace(w, s_sh_ug=s)
        if control == "experts off by one" and rank == tp - 1:
            op.w = _experts_off_by_one(w)
        out = op.launch(*ins, **kw)
        rt.advance_step()
        torch.cuda.synchronize()
        if any(_error_words(rt)):
            print(f"rank {rank}: error words {_error_words(rt)}", flush=True)
            return False
        a = ffn_input(rt, args.rows).float()
        sel, prob = moe_slots(rt, args.rows)
        assert bool((sel[:valid, 0] == N_EXPERTS).all())
        if EP and control is None:
            got = sel[:, 1:].sort(-1).values.cpu()
            steered = torch.equal(got, plan.sort(-1).values.int())
        refs = []
        for quant in (True, False) if control is None else (True,):
            _CLAMPED[:] = [0, 0, 0]
            x32 = _moe_ref(a, w, sel, prob, rank, tp, valid, quant)
            if quant and control is None:
                clamped = tuple(_CLAMPED)
            dist.all_reduce(x32)
            refs.append(_rel(out[0][:valid], x32[:valid]))
            if quant and control is None:
                rows_rel = [_rel(out[0][s], x32[s]) for s in range(valid)]
                srv = _moe_ref(a, w, sel, prob, rank, tp, valid, True, served=False)
                dist.all_reduce(srv)
                served = (
                    _rel(out[0][:valid], srv[:valid]),
                    _rel(srv[:valid], x32[:valid]),
                )
        if EP and control is None:
            digest = f"; digest of x {_digest(out[0])[:16]}"
        results.append(refs[0])
        if control is None:
            plain = refs[1]
            fits = resident(rt, rank)
        rt.close()
    text = (
        f"rank {rank}: MoE x vs the FP8-input f32 MoE rel {results[0]:.3e} (the "
        f"worst row {max(rows_rel):.3e}; vs an unquantized f32 "
        f"MoE {plain:.3e}; vs the FP8-input MoE with the shared expert's mid rounded "
        f"to bf16 before its quantization {served[0]:.3e}, the two references "
        f"{served[1]:.3e} "
        f"apart; this rank's part of the reference clamped {clamped[0]} gates and "
        f"{clamped[1]} ups of {clamped[2]} at the SwiGLU limit); one rank's down "
        f"scales x2: {results[1]:.3e}, the shared "
        f"expert's up rows on its gate rows' scales: {results[2]:.3e}"
    )
    if EP:
        text += (
            f", one rank's experts off by one: {results[3]:.3e}; routing as steered "
            f"{steered}, rows {[f'{v:.2e}' for v in rows_rel]}{digest}"
        )
    print(text, flush=True)
    bound = bounds.MOE_X_ROW_REL
    held = bounds.judge_rows(
        f"rank {rank}: MoE at {args.rows} rows",
        "the output against the FP8-input f32 MoE, a row's relative L2",
        rows_rel,
        bound,
    )
    # a control must be past the bound the rows are held to
    caught = bound is not None and min(results[1:]) > bound
    print(
        f"rank {rank}: every negative control is past the rows' bound: {caught}",
        flush=True,
    )
    return held and caught and fits and steered


# ``--check-fused-moe``: a row's routed experts, summed, against SGLang's own call for
# them. The bound on a row's distance (relative L2) between the launch and the server:
# three times the largest this check measured on MI300X at 6 and 12 rows, with the
# row-major and with the expert-major stages, on FFN input rows a norm's and 4 times
# a norm's, rounded up to two digits.
ROUTED_X_VS_SERVED = 1.6e-2
# Not a tolerance on the launch's arithmetic but a statement against the served path:
# the launch may be at most a tenth farther from the f32 sum than SGLang's own runner
# is, plus what the runner's own runs on the same inputs differ by. The tenth is
# chosen.
ROUTED_VS_F32_SLACK = 1.1


def routed_distances(got, served, ref) -> dict:
    """The squared distances ``--check-fused-moe`` judges, one value a row. ``got``:
    the launch's rows; ``served``: the server's on the same inputs (two runs or more;
    the first is the one compared); ``ref``: the f32 sum; each [rows, HIDDEN]. ``ls``:
    launch to server; ``s``: the server's rows; ``u``: the server's other runs to its
    first, the largest; ``l``: launch to the f32 sum; ``v``: server to the f32 sum;
    ``r``: the f32 sum's rows."""

    def sq(t):
        return t.double().square().sum(-1)

    first = served[0].double()
    return {
        "ls": sq(got.double() - first),
        "s": sq(first),
        "u": torch.stack([sq(s.double() - first) for s in served[1:]]).amax(0),
        "l": sq(got.double() - ref.double()),
        "v": sq(first - ref.double()),
        "r": sq(ref),
    }


def routed_zero_probe(out) -> float:
    """The largest magnitude of the output of a launch that ran with every down scale
    0 (the routed experts' and the shared expert's): 0, or the output holds something
    that is not an expert's."""
    return float(out.float().abs().max())


def routed_strays(served, held) -> int:
    """How many values of one rank's server rows are not 0 on the rows none of whose
    experts the rank holds (``held``: a row's number of experts on the rank)."""
    return int((served[held == 0] != 0).sum())


def fused_moe_problems(d, bound, zero_max, stray, controls, finite) -> list:
    """What ``--check-fused-moe`` holds against a run (nothing: it passes). ``d``:
    ``routed_distances`` over every row of every launch; ``bound``: a row's largest
    distance from the server's; ``zero_max``: the largest magnitude of the
    launch's output with every down scale 0; ``stray``: the values of the server's
    rows that are not 0 where the rank holds none of the row's experts; ``controls``:
    name -> the smallest distance of a row the control touches; ``finite``: no value
    of the launch, of the server or of the f32 sum is a NaN or an infinity."""
    if not finite:
        return ["a value of the launch, of the server or of the f32 sum is not finite"]
    problems = []
    if zero_max != 0:
        problems.append(
            f"with every down scale 0 the launch's output is not 0 (to {zero_max:.3e})"
        )
    if stray:
        problems.append(
            f"{stray} values of the server's rows are not 0 where the rank holds none "
            "of the row's experts"
        )
    if float(d["s"].min()) == 0 or float(d["r"].min()) == 0:
        problems.append("a row of the server's or of the f32 sum is all 0")
    if problems:
        # what was compared is not the routed experts' sum: no distance is judged
        return problems
    rows = (d["ls"] / d["s"]).sqrt()
    if float(rows.max()) > bound:
        problems.append(f"a row is {float(rows.max()):.3e} from the server's")
    d_l = float((d["l"].sum() / d["r"].sum()).sqrt())
    d_s = float((d["v"].sum() / d["r"].sum()).sqrt())
    again = float((d["u"] / d["s"]).sqrt().max())
    if d_l > ROUTED_VS_F32_SLACK * d_s + again:
        problems.append(
            f"the launch is {d_l:.3e} from the f32 sum, the server {d_s:.3e} (two runs "
            f"of it {again:.3e} apart)"
        )
    for name, least in controls.items():
        if not least > bound:
            problems.append(f"the control '{name}' is not caught ({least:.3e})")
    return problems


def check_fused_moe(args, rank, tp, group, device) -> bool:
    """A MoE launch's routed experts against SGLang's own call for them: its AITER
    runner (``AiterRunnerCore.run``, which a server's MoE layer calls and which calls
    ``aiter.fused_moe``), given the launch's own FFN input rows, slots and route
    weights and the rank's experts as SGLang holds them (their block scales, the mask
    of the experts the rank holds, the SwiGLU limit, gate rows before up rows).
    ``--launches`` launches on fresh inputs, each steered as ``--check-moe`` steers
    (``ep_route_plan``: rows whose 8 experts are one rank's, rows spread over the
    ranks).

    What is compared is a row's routed experts, summed over the ranks. The launch runs
    with the shared expert's down scales 0 on every rank, so that its output is that
    sum; shown first: with the routed experts' down scales 0 as well the output is 0,
    and the server's row of a rank that holds none of the row's experts is 0. The
    server's rows of the ranks are added in f32 and rounded to bf16 once, as the
    launch adds its ranks' partials. Held (``fused_moe_problems``):

    - a row of the launch is within ``ROUTED_X_VS_SERVED`` of the server's;
    - over all rows the launch is no further from the f32 sum (``_moe_ref``: the FP8
      input rows and mids, the rest in f32) than the server is, but for
      ``ROUTED_VS_F32_SLACK`` and what the server's own runs differ by: it is run
      three times on the same inputs, and its runs need not be the same bytes;
    - with one rank's routed down scales doubled, or one rank's experts one place off,
      every row that rank has a part in is further than the bound (negative controls).

    Printed once: the arguments SGLang's runner hands ``aiter.fused_moe``. A runner
    that does not call it fails the check: the comparison is with that call."""
    # SGLANG_USE_AITER is the recipe's variable (a server runs with it), as in
    # ``stock_topk``: set in the check's own process before SGLang is imported
    os.environ.setdefault("SGLANG_USE_AITER", "1")
    import aiter.fused_moe as fm
    import msgspec
    from aiter.ops.flydsl.moe_common import GateMode
    from sglang.srt.layers.moe.moe_runner import aiter as runner
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

    from sgl_amd_mono.glm53_flash.gfx942.config import SWIGLU_LIMIT
    from sgl_amd_mono.glm53_flash.gfx942.packing import pack_bf16

    if args.kind != "ffn" or not EP or args.pad_rows:
        raise SystemExit("--check-fused-moe takes --kind ffn --ep and no --pad-rows")
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = args.rows
    rt, launches, _, _ = build(args, "ffn", rank, tp, group, device)
    op, kw = launches[0]
    w0 = op.w
    # AITER reads the experts' layout off this mark, which SGLang's loader sets
    marks = [getattr(t, "is_shuffled", False) for t in (w0.w_ug, w0.w_dn)]
    if not all(marks):
        print(f"rank {rank}: experts not marked is_shuffled: {marks}", flush=True)
        return False
    experts = N_EXPERTS // tp
    first = rank * experts
    mask = torch.zeros(N_EXPERTS, dtype=torch.int32, device=device)
    mask[first : first + experts] = 1
    kind = runner.AiterQuantType.PER_128X128
    core = runner.AiterRunnerCore(
        MoeRunnerConfig(activation="silu", is_gated=True, swiglu_limit=SWIGLU_LIMIT)
    )
    quant = runner.AiterMoeQuantInfo(
        w13_weight=w0.w_ug,
        w2_weight=w0.w_dn,
        quant_type=kind,
        w13_scale=w0.s_ug,
        w2_scale=w0.s_dn,
        expert_mask=mask,
        swiglu_limit=SWIGLU_LIMIT,
        fused_moe_kwargs={"gate_mode": GateMode.SEPARATED.value},
    )
    told = {}
    real = fm.fused_moe

    def spy(*positional, **named):
        told.update(named, positional=len(positional))
        return real(*positional, **named)

    # SGLang's runner reads the signature of what it calls (which arguments it may
    # hand over): through the spy it reads the real function's
    spy.__wrapped__ = real

    def served(a, ids, wts):
        """The rank's routed experts of the rows, summed, as a server makes them."""
        out = core.run(
            runner.AiterRunnerInput(
                hidden_states=a, topk_ids=ids, topk_weights=wts, quant_type=kind
            ),
            quant,
            {},
        ).hidden_states
        torch.cuda.synchronize()
        return out.float().clone()

    def run(w, ins):
        op.w = w
        out = op.launch(*ins, **kw)
        rt.advance_step()
        torch.cuda.synchronize()
        return out[0].clone()

    plan = ep_route_plan(rows, tp)
    no_shared = torch.zeros_like(w0.s_sh_dn)
    parts, most, controls = {}, [], {}
    stray = torch.zeros(1, device=device)
    zero_max, finite, steered, differ = 0.0, True, True, 0
    clamped = [0, 0, 0]
    for n in range(args.launches):
        x, res, post, comb = layer_inputs(rows, device, seed=100 + n)
        ins = ((x / tp).contiguous(), res, post, comb)
        # as drawn first: the launch's FFN input, which the router is built for
        run(w0, ins)
        a = ffn_input(rt, rows).clone()
        router = steer_router(a.float(), plan)
        w = msgspec.structs.replace(w0, w_r=pack_bf16(router), s_sh_dn=no_shared)
        if n == 0:
            nothing = msgspec.structs.replace(w, s_dn=torch.zeros_like(w.s_dn))
            zero_max = routed_zero_probe(run(nothing, ins))
        got = run(w, ins)
        if any(_error_words(rt)):
            print(f"rank {rank} launch {n}: error words {_error_words(rt)}", flush=True)
            return False
        sel, prob = moe_slots(rt, rows)
        ids, wts = sel[:, 1:].contiguous(), prob[:, 1:].contiguous()
        steered = steered and torch.equal(
            ids.sort(-1).values.cpu(), plan.sort(-1).values.int()
        )
        held = ((ids >= first) & (ids < first + experts)).sum(-1).float()
        runs = []
        for k in range(3):
            if n == 0 and k == 0:
                fm.fused_moe = spy
            try:
                s = served(a, ids, wts)
            finally:
                fm.fused_moe = real
            if k == 0:
                stray += routed_strays(s, held)
            dist.all_reduce(s)
            runs.append(s.bfloat16().float())
        _CLAMPED[:] = [0, 0, 0]
        ref = _moe_ref(a.float(), w, sel, prob, rank, tp, rows, True)
        clamped = [c + d for c, d in zip(clamped, _CLAMPED)]
        dist.all_reduce(ref)
        finite = finite and all(
            bool(torch.isfinite(t.float()).all()) for t in (got, *runs, ref)
        )
        differ += int((got.float() != runs[0]).sum())
        for name, v in routed_distances(got, runs, ref).items():
            parts.setdefault(name, []).append(v)
        # a row's largest number of experts on one rank: what the server's runs
        # differ by is shown apart for the rows where it is 3 or more
        dist.all_reduce(held, op=dist.ReduceOp.MAX)
        most.append(held)
        if n == 0:
            off = _experts_off_by_one(w)
            for name, wc, who in (
                ("down x2", msgspec.structs.replace(w, s_dn=w.s_dn * 2), 0),
                ("experts off by one", off, tp - 1),
            ):
                changed = run(wc if rank == who else w, ins)
                cd = routed_distances(changed, [runs[0]] * 2, ref)
                touched = (ids // experts == who).any(-1)
                far = (cd["ls"] / cd["s"]).sqrt()[touched]
                controls[name] = float(far.min()) if far.numel() else 0.0
    fits = resident(rt, rank)
    rt.close()
    dist.all_reduce(stray)
    d = {name: torch.cat(v) for name, v in parts.items()}
    problems = fused_moe_problems(
        d, ROUTED_X_VS_SERVED, zero_max, int(stray), controls, finite
    )
    if not steered:
        problems.append("the routing is not the plan's")
    if not fits:
        problems.append("the launch is not resident")
    if not told:
        # the spy saw no call: what was compared is not what a server's layer calls
        problems.append("SGLang's runner did not call aiter.fused_moe")
    if rank == 0:
        shown = {
            k: (tuple(v.shape), str(v.dtype)) if isinstance(v, torch.Tensor) else v
            for k, v in told.items()
        }
        print(f"rank 0: SGLang's runner hands aiter.fused_moe {shown}", flush=True)
    rows_far = (d["ls"] / d["s"]).sqrt()
    again = (d["u"] / d["s"]).sqrt()
    many = torch.cat(most) >= 3
    print(
        f"rank {rank}: routed experts vs SGLang's AITER runner, {args.launches} "
        f"launches of {rows} rows, act gain {ACT_GAIN}: a row at most "
        f"{float(rows_far.max()):.3e} from the server's (bound {ROUTED_X_VS_SERVED}; "
        f"{differ} of {rows_far.numel() * HIDDEN} bf16 values differ); over all rows "
        f"the launch is {float((d['l'].sum() / d['r'].sum()).sqrt()):.3e} from the "
        f"f32 sum, the server {float((d['v'].sum() / d['r'].sum()).sqrt()):.3e}; two "
        f"runs of the server differ by at most "
        f"{float(again[many].max()) if bool(many.any()) else 0.0:.3e} on rows with 3 "
        f"or more experts on a rank, "
        f"{float(again[~many].max()) if bool((~many).any()) else 0.0:.3e} on the "
        f"others; with every down scale 0 the output is at most {zero_max:.3e}, and "
        f"{int(stray)} values of the server's rows are not 0 where a rank holds none "
        f"of the row's experts; the f32 sum clamped {clamped[0]} gates and "
        f"{clamped[1]} ups of {clamped[2]} at the SwiGLU limit; controls "
        f"{ ({k: f'{v:.3e}' for k, v in controls.items()}) }; routing as steered "
        f"{steered} -> {'ok' if not problems else 'FAILED: ' + '; '.join(problems)}",
        flush=True,
    )
    return not problems


def check_act(args, rank, tp, group, device, saturated: bool = False) -> bool:
    """The MoE launch's FP8 activations against SGLang's own quantizer on the same rows
    (AITER's ``per_1x128``, what a server runs before each expert GEMM on gfx942).
    ``--launches`` launches on fresh inputs; after each, the launch's bf16 FFN input
    rows and the bf16 mids of the slots this rank ran are read back from its scratch,
    with the FP8 bytes and the f32 block scales the launch made of them, and AITER
    quantizes the same bf16 rows: every scale must be the same bits and every byte the
    same byte (input rows; routed experts' mids). Control: AITER on the rows turned by
    one block gives other scales.

    This rank's slice of the shared expert's mid is not quantized by ``per_1x128`` on
    a server: AITER's block-scale GEMM writes gate | up in bf16 and AITER's fused
    clamp + SiLU + multiply quantizes its f32 product a 128, the scale the largest
    magnitude over 240. The launch makes it the same way, and two things are held:

    - the bytes and scales it made of its own f32 mid are that kernel's rule on the
      same f32 values (``fused``, in torch), bit for bit;
    - its bytes against the ones those two kernels make of the launch's FP8 input
      rows (``served``): the same but for the order of the gate and up sums, which
      moves a bf16 rounding of a sum now and then. At most ``SHARED_MID_BYTES`` of
      the bytes may differ and the two mids, as their bytes and scales give them, be
      ``SHARED_MID_REL`` apart. Also printed: the distance between the shared
      expert's down outputs of the two, and how many gates and ups were past the
      SwiGLU limit;
    - its f32 mid against that kernel's formula (``silu_mul``, in torch) on AITER's
      own gate | up, value by value: where the bits differ a gate or up sum rounded
      to another bf16 value. So none of them may be a rounding apart
      (``SHARED_MID_NEAR_STEPS``), and each must be the formula's value with the
      gate, the up or both one bf16 value off, or sit where one of the two sums is
      next to zero and both mids with it (``SHARED_MID_TINY``). The formula is
      checked first: quantized by ``fused`` it must give that kernel's own scales
      and bytes.

    ``saturated`` (``--check-saturated`` on an ``ffn`` launch): the same on a shared
    expert whose first gate block's scales are ``SAT_SHARED`` times theirs, so that
    about half of those 128 gates of every row are past the overflow of the f32 exp
    (1 + exp(-gate) is +inf, where SiLU's quotient has an infinite divisor) and the
    others at the SwiGLU limit. Held as well: every row has such a gate; where the
    server's gate is below ``SAT_GATE`` the launch's f32 mid is a zero, as that
    kernel's formula gives it (gate / inf x up); every f32 mid and the launch's
    output are finite. A quotient that is a NaN for an infinite divisor fails all
    of it."""
    import msgspec
    from aiter import QuantType
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
    from aiter.ops.quant import get_hip_quant
    from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul

    from sgl_amd_mono.glm53_flash.gfx942.config import SWIGLU_LIMIT, TOP_K
    from sgl_amd_mono.glm53_flash.gfx942.layout import mid_row

    if not EP:
        raise SystemExit("--check-act takes --kind ffn --ep")
    torch.backends.cuda.matmul.allow_tf32 = False
    quant = get_hip_quant(QuantType.per_1x128)
    rows = args.rows
    rt, launches, _, _ = build(args, "ffn", rank, tp, group, device)
    op, kw = launches[0]
    w = op.w
    if saturated:
        # this rank's first gate block: 128 gate rows, every block of columns
        s_ug = w.s_sh_ug.clone()
        s_ug[0] *= SAT_SHARED
        w = op.w = msgspec.structs.replace(w, s_sh_ug=s_ug)
    w_ug32 = _dequant(w.w_sh_ug, w.s_sh_ug, True)
    w_dn32 = _dequant(w.w_sh_dn, w.s_sh_dn, True)
    key = rt.key
    r_inter, sh_inter = key.inter, key.shared_inter or key.inter
    mid_cols = mid_row(r_inter, sh_inter)
    first = rank * key.experts

    def words(name, n):
        """The first n value words of a mailbox (a pair is value, tag)."""
        return rt.scratch[rt.sc[name] :].view(torch.int32)[: 2 * n : 2].contiguous()

    def stock(x):
        y, sc = quant(x.contiguous(), quant_dtype=FP8)
        return y.contiguous().view(torch.uint8).view(x.shape), sc.float().view(
            x.shape[0], -1
        )

    names = ("input rows", "routed mids", "shared mids")
    tot = {
        n: [0, 0, 0, 0] for n in names
    }  # blocks, scales that differ, bytes, bytes that differ

    def fused(x):
        """The quantization of AITER's fused clamp + SiLU + multiply (``_fp8_quant_op``)
        of f32 values, in torch: the scale a 128 is max(largest magnitude, ACT_FLOOR)
        / ACT_MAX, a value x (1 / scale) to the nearest FP8 value. The divisor is a
        tensor: by a Python scalar torch multiplies by the reciprocal on a card."""
        b = x.contiguous().view(x.shape[0], -1, ACT_BLOCK)
        top = torch.tensor(ACT_MAX, dtype=torch.float32, device=x.device)
        sc = b.abs().amax(-1).clamp_min(ACT_FLOOR) / top
        y = (b * (1.0 / sc)[..., None]).clamp(-ACT_MAX, ACT_MAX).to(FP8)
        return y.contiguous().view(torch.uint8).view(x.shape), sc

    unit = torch.ones((), dtype=torch.float32, device=device)
    log2e = torch.tensor(1.44269504089, dtype=torch.float32, device=device)

    def silu_mul(gate, up):
        """What AITER's fused clamp + SiLU + multiply quantizes, in torch: the f32
        product of its f32 gate and up (``_silu_exp2``; the gate clamped from above,
        the up both ways). Every operand is a tensor, as in ``fused``."""
        up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        gate = gate.clamp(max=SWIGLU_LIMIT)
        return gate / (unit + torch.exp2(-(gate * log2e))) * up

    def bf16_off(x, k):
        """The bf16 values ``k`` (1 or -1) values further from zero than ``x``'s (a
        zero stays a zero going nearer)."""
        bits = x.contiguous().view(torch.int16).int() & 0xFFFF
        mag = ((bits & 0x7FFF) + k).clamp(0, 0x7F7F)
        bits = (bits & 0x8000) | mag
        bits = torch.where(bits >= 0x8000, bits - 0x10000, bits)
        return bits.to(torch.int16).view(torch.bfloat16)

    def compare(name, x, got8, got_s, rule=stock):
        ref8, ref_s = rule(x)
        got8, got_s = got8.contiguous(), got_s.contiguous()
        t = tot[name]
        t[0] += ref_s.numel()
        t[1] += int((ref_s.view(torch.int32) != got_s.view(torch.int32)).sum())
        t[2] += ref8.numel()
        t[3] += int((ref8 != got8).sum())
        return ref_s

    # against a server's shared mid: blocks, scales that differ, bytes, bytes that
    # differ, of them by one FP8 step, gate | up values, of them the f32 GEMM's differ,
    # bytes 0x80 on either side (no number in FNUZ), the server's gates past the SwiGLU
    # limit, its ups past it either way
    srv = [0] * 10
    # squared norms, each a difference and what it is taken against: the mids, the
    # shared expert's down outputs, gate | up (AITER's GEMM against an f32 GEMM)
    sq = [0.0] * 6
    # the f32 mids against the kernel's formula on AITER's gate | up: values, of them
    # not the same bits, of those a rounding apart; the formula quantized by ``fused``
    # against the kernel's own output: scales that differ, bytes that differ; and of
    # the values further apart, those that are the formula with one of gate and up a
    # bf16 value off, with both, those where a sum is next to zero, the rest
    f32 = [0] * 9
    tiny = [0.0]  # the largest such sum met, over its row's rms
    # ``saturated``: the server's gates below SAT_GATE, of them the launch's f32 mids
    # that are not a zero, rows without such a gate, f32 mids that are not finite,
    # values of the launch's output that are not; then the server's gates from
    # SAT_GATE up to SAT_BAND, and of them the mids whose bits are not the formula's
    sat = [0] * 7

    def value(q8, s):
        """FP8 bytes [rows, n] and their f32 block scales, in f32."""
        return q8.contiguous().view(FP8).float() * s.repeat_interleave(ACT_BLOCK, 1)

    def place(q8):
        """A byte's place on the FNUZ scale: its 7 magnitude bits, signed."""
        b = q8.int()
        return (b & 0x7F) * (1 - 2 * (b >> 7))

    def served(x8, xs, got8, got_s, got32):
        """The launch's FP8 mid of its slice of the shared expert against a server's of
        the same FP8 input rows ``x8`` (scales ``xs``): AITER's block-scale GEMM on the
        (16, 16)-shuffled gate | up tensor, its bf16 output through AITER's fused clamp
        + SiLU + multiply, quantized a 128 inside that kernel. The GEMM's scale operand
        is column-major, as SGLang hands it over. ``got32`` is the launch's f32 mid,
        against the kernel's formula on the same gate | up."""
        x8 = x8.contiguous().view(FP8)
        gu = gemm_a8w8_blockscale_bpreshuffle(
            x8,
            w.w_sh_ug.contiguous().view(FP8),
            xs.t().contiguous().t(),
            w.s_sh_ug.contiguous(),
            dtype=torch.bfloat16,
        )
        ref8, ref_s = fused_clamp_act_mul(
            gu.contiguous(),
            swiglu_limit=SWIGLU_LIMIT,
            activation="silu",
            dtype_quant=FP8,
        )
        ref8 = ref8.contiguous().view(torch.uint8).view(got8.shape)
        ref_s = ref_s.float().contiguous().view(got_s.shape)
        got8, got_s = got8.contiguous(), got_s.contiguous()
        srv[0] += ref_s.numel()
        srv[1] += int((ref_s.view(torch.int32) != got_s.view(torch.int32)).sum())
        srv[2] += ref8.numel()
        srv[3] += int((ref8 != got8).sum())
        srv[4] += int(((place(ref8) - place(got8)).abs() == 1).sum())
        srv[7] += int((ref8 == 0x80).sum()) + int((got8 == 0x80).sum())
        # the same GEMM in f32 on the dequantized rows: says the call above is the
        # shared expert's gate | up (a wrong layout is far off, not a rounding apart)
        gu32 = (value(x8, xs) @ w_ug32.T).bfloat16()
        gate, up = gu.float().chunk(2, -1)
        srv[8] += int((gate > SWIGLU_LIMIT).sum())
        srv[9] += int((up.abs() > SWIGLU_LIMIT).sum())
        srv[5] += gu.numel()
        srv[6] += int((gu32.view(torch.int16) != gu.view(torch.int16)).sum())
        # before the quantization: the formula on this gate | up is the kernel's when
        # ``fused`` makes the kernel's scales and bytes of it; the launch's f32 mid
        # against it, in f32 steps (the bits of two values of one sign, subtracted)
        ref32 = silu_mul(gate, up)
        if saturated:
            bits = got32.contiguous().view(torch.int32)
            over = gate < SAT_GATE
            band = (gate >= SAT_GATE) & (gate < SAT_BAND)
            sat[0] += int(over.sum())
            sat[1] += int((over & ((bits & 0x7FFFFFFF) != 0)).sum())
            sat[2] += int((over.sum(-1) == 0).sum())
            sat[3] += int((~torch.isfinite(got32)).sum())
            sat[5] += int(band.sum())
            sat[6] += int((band & (bits != ref32.contiguous().view(torch.int32))).sum())
        m8, m_s = fused(ref32)
        f32[3] += int((m_s.view(torch.int32) != ref_s.view(torch.int32)).sum())
        f32[4] += int((m8 != ref8).sum())
        a = got32.contiguous().view(torch.int32).long()
        b = ref32.contiguous().view(torch.int32).long()
        zeros = ((a | b) & 0x7FFFFFFF) == 0
        steps = (a - b).abs()
        near = (((a ^ b) >= 0) & (steps <= SHARED_MID_NEAR_STEPS)) | zeros
        f32[0] += a.numel()
        f32[1] += int((a != b).sum())
        f32[2] += int(((a != b) & near).sum())
        far = (a != b) & ~near
        if bool(far.any()):
            # a sum that rounded to the next bf16 value: the launch's mid is then the
            # formula's with that gate or up (or both) one bf16 value off
            g16, u16 = gu.chunk(2, -1)
            one_off = torch.zeros_like(far)
            both_off = torch.zeros_like(far)
            got = got32.contiguous().view(torch.int32)
            for kg in (0, 1, -1):
                for ku in (0, 1, -1):
                    if kg == 0 and ku == 0:
                        continue
                    g2 = g16 if kg == 0 else bf16_off(g16, kg)
                    u2 = u16 if ku == 0 else bf16_off(u16, ku)
                    hit = silu_mul(g2.float(), u2.float()).view(torch.int32) == got
                    if kg == 0 or ku == 0:
                        one_off |= hit
                    else:
                        both_off |= hit
            f32[5] += int((far & one_off).sum())
            f32[6] += int((far & ~one_off & both_off).sum())
            rest = far & ~one_off & ~both_off
            if bool(rest.any()):
                rms = gu.float().square().mean(-1, keepdim=True).sqrt()
                low = torch.minimum(g16.float().abs(), u16.float().abs()) / rms
                top = 2 * SWIGLU_LIMIT * SHARED_MID_TINY * rms
                zero = (low <= SHARED_MID_TINY) & (
                    torch.maximum(got32.abs(), ref32.abs()) <= top
                )
                f32[7] += int((rest & zero).sum())
                f32[8] += int((rest & ~zero).sum())
                tiny[0] = max(tiny[0], float(low[rest].max()))
        mine, theirs = value(got8, got_s), value(ref8, ref_s)
        pairs = (
            (mine - theirs, theirs),
            ((mine - theirs) @ w_dn32.T, theirs @ w_dn32.T),
            (gu32.float() - gu.float(), gu.float()),
        )
        for i, (d, ref) in enumerate(pairs):
            sq[2 * i] += float(d.double().square().sum())
            sq[2 * i + 1] += float(ref.double().square().sum())

    control = True
    for n in range(args.launches):
        x, res, post, comb = layer_inputs(rows, device, seed=100 + n)
        out = op.launch((x / tp).contiguous(), res, post, comb, **kw)
        rt.advance_step()
        torch.cuda.synchronize()
        if any(_error_words(rt)):
            print(f"rank {rank} launch {n}: error words {_error_words(rt)}", flush=True)
            return False
        if saturated:
            sat[4] += sum(int((~torch.isfinite(t.float())).sum()) for t in out)
        a = ffn_input(rt, rows).clone()
        xq = words("xq", rows * HIDDEN // 4).view(torch.uint8).view(rows, HIDDEN)
        xqs = words("xqs", rows * HIDDEN // ACT_BLOCK).view(torch.float32)
        ref_s = compare("input rows", a, xq, xqs.view(rows, -1))
        if n == 0:
            turned = stock(a.roll(ACT_BLOCK, 1))[1]
            control = not torch.equal(turned, ref_s)
        sel, _ = moe_slots(rt, rows)
        mid = words("mid", rows * mid_cols // 2).view(torch.bfloat16)
        mid = mid.view(rows, mid_cols)
        midq = (
            words("midq", rows * mid_cols // 4).view(torch.uint8).view(rows, mid_cols)
        )
        mids = words("midqs", rows * mid_cols // ACT_BLOCK).view(torch.float32)
        mids = mids.view(rows, mid_cols // ACT_BLOCK)
        # the routed slots this rank ran: slot k + 1 of a row holds pick k
        mine = (sel[:, 1:] >= first) & (sel[:, 1:] < first + key.experts)
        r, k = mine.nonzero(as_tuple=True)
        if r.numel():
            cols = k[:, None] * r_inter + torch.arange(r_inter, device=device)[None]
            blocks = cols[:, ::ACT_BLOCK] // ACT_BLOCK
            compare(
                "routed mids",
                mid[r[:, None], cols],
                midq[r[:, None], cols],
                mids[r[:, None], blocks],
            )
        sh = slice(TOP_K * r_inter, TOP_K * r_inter + sh_inter)
        shb = slice(sh.start // ACT_BLOCK, sh.stop // ACT_BLOCK)
        mid_sh = words("mid_sh", rows * sh_inter).view(torch.float32)
        mid_sh = mid_sh.view(rows, sh_inter)
        compare("shared mids", mid_sh, midq[:, sh], mids[:, shb], fused)
        served(xq, xqs.view(rows, -1), midq[:, sh], mids[:, shb], mid_sh)
    fits = resident(rt, rank)
    rt.close()
    ok = fits and control
    for name in names:
        b, ds, by, dby = tot[name]
        same = ds == 0 and dby == 0 and b > 0
        ok = ok and same
        rule = "fused clamp + SiLU + multiply" if name == "shared mids" else "per_1x128"
        print(
            f"rank {rank}: {name} over {args.launches} launches: {b} blocks, the scale "
            f"differs from AITER's {rule} in {ds}; {by} bytes, {dby} differ: "
            f"{'the same bytes' if same else 'NOT the same'}",
            flush=True,
        )
    print(
        f"rank {rank}: AITER on the rows turned by one block gives other scales "
        f"{control}; the launch's FP8 activations are SGLang's {ok}",
        flush=True,
    )
    rel = [(sq[2 * i] / max(sq[2 * i + 1], 1e-300)) ** 0.5 for i in range(3)]
    b, ds, by, dby, one, g, dg, nan, gclamp, uclamp = srv
    # the comparison is sound when AITER's GEMM is the shared expert's gate | up (the
    # f32 GEMM a bf16 rounding apart: a value rounded to bf16 is within 2^-8 of it,
    # 3.9e-3, and 1e-2 is that with room) and every byte is a number; the launch's
    # mid is a server's when no more than the order of the sums separates them
    sound = b > 0 and nan == 0 and rel[2] <= 1e-2
    close = sound and dby <= SHARED_MID_BYTES * by and rel[0] <= SHARED_MID_REL
    print(
        f"rank {rank}: shared mids against a server's (AITER's block-scale GEMM, then "
        f"its fused clamp + SiLU + multiply quantizing the f32 product) over "
        f"{args.launches} launches: {b} blocks, the scale differs in {ds} "
        f"({ds / max(b, 1):.3%}); {by} bytes, {dby} differ ({dby / max(by, 1):.3%}), "
        f"{one} of them by one FP8 step, {nan} bytes 0x80; the mid as its bytes and "
        f"scales give it differs by rel {rel[0]:.3e}, the shared expert's down output "
        f"of it by rel {rel[1]:.3e}; AITER's gate | up against an f32 GEMM on the same "
        f"FP8 rows: {dg} of {g} bf16 values differ, rel {rel[2]:.3e}; of them "
        f"{gclamp} gates and {uclamp} ups are past the SwiGLU limit (clamped); a "
        f"sound measurement {sound}; a server's but for the order of the sums "
        f"(at most {SHARED_MID_BYTES:.2%} of the bytes, rel {SHARED_MID_REL}) {close}",
        flush=True,
    )
    n32, d32, near32, ms, m8, one_off, both_off, at_zero, neither = f32
    formula = b > 0 and ms == 0 and m8 == 0
    exact = formula and near32 == 0 and neither == 0
    print(
        f"rank {rank}: shared mids in f32 against that kernel's formula on AITER's own "
        f"gate | up over {args.launches} launches: the formula quantized is the "
        f"kernel's output {formula} ({ms} of {b} scales and {m8} of {by} bytes differ); "
        f"{n32} f32 mids, {d32} not the same bits ({d32 / max(n32, 1):.3%}), "
        f"{near32} of them a rounding apart (within {SHARED_MID_NEAR_STEPS} f32 "
        f"steps); of the others {one_off} are the formula with the gate or the up one "
        f"bf16 value off, {both_off} with both, {at_zero} sit where a sum is next to "
        f"zero (the largest {tiny[0]:.1e} of its row's rms, at most "
        f"{SHARED_MID_TINY}), {neither} are neither; the launch's arithmetic is the "
        f"kernel's wherever the sums are {exact}",
        flush=True,
    )
    if saturated:
        over, not_zero, bare, not_finite, out_bad, band, band_off = sat
        held = over > 0 and not_zero == 0 and bare == 0
        held = held and not_finite == 0 and out_bad == 0
        print(
            f"rank {rank}: the shared expert's first gate block at {SAT_SHARED:g} "
            f"times its scales over {args.launches} launches: {over} of the server's "
            f"gates are below {SAT_GATE} (past the overflow of the f32 exp), {bare} "
            f"rows have none; there the launch's f32 mid is a zero, the formula's "
            f"value, but for {not_zero}; {not_finite} f32 mids and {out_bad} values "
            f"of the launch's output are not finite; {band} gates from {SAT_GATE} "
            f"to {SAT_BAND} (next to the overflow, and where the divisor's "
            f"reciprocal is below the smallest normal f32), {band_off} mids there "
            f"not the formula's bits; SGLang's values past the overflow {held}",
            flush=True,
        )
        return ok and close and exact and held
    return ok and close and exact


def _verify_scratch(state, requests: int, L: int, tp: int, device):
    """``state`` with SGLang's verify scratch of ``requests`` requests of ``L`` rows:
    the recurrent cells NaN and the conv windows zero, so that a cell nothing wrote
    shows."""
    from msgspec.structs import replace

    from sgl_amd_mono.glm53_flash.gfx942.config import KDA_DIM, KDA_HEADS, KDA_PROJ

    P, H, D = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
    return replace(
        state,
        inter_rec=torch.full(
            (requests + 1, L, H, D, D),
            float("nan"),
            dtype=torch.float32,
            device=device,
        ),
        inter_conv=torch.zeros(
            requests + 1, L, 3, 3 * P, dtype=torch.bfloat16, device=device
        ),
    )


def _dense_verify_runtime(args, W, L, emb, rank, tp, group, device):
    """A dense verify launch of ``L`` rows a request at ``W`` rows (its runtime and
    op), on AITER-shuffled dense FP8 with ``--shuffled``. With ``emb`` (this rank's
    embedding rows): the launch from the step's tokens, a (request, head) shared out
    as ``--kda-parts`` says. Without: the launch on given rows, built unsplit."""
    from sgl_amd_mono.glm53_flash.gfx942.kernel import FlashBuild
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashLayerOp, FlashRuntime

    tokens = emb is not None
    key = FlashBuild(
        rows=W,
        tp=tp,
        launches_per_step=1,
        inter=GLOBAL_INTER // tp,
        kda=True,
        dense=True,
        dense_shuffled=args.shuffled,
        tokens=tokens,
        verify=L,
        kda_parts=args.kda_parts if tokens else 1,
        stop=False,
    )
    rt = FlashRuntime(key, rank, group, device)
    rt.set_deadline(args.deadline)
    op = FlashLayerOp(
        rt,
        dense_weights(rank, tp, device, args.shuffled),
        0,
        kda=kda_weights(rank, tp, device),
        embedding=emb,
    )
    return rt, op


def check_embed_verify(args, rank, tp, group, device) -> bool:
    """The launch from the step's tokens in its verify form (``--verify`` L rows a
    request: what a server runs for layer 0 of an MTP verify step) against the dense
    verify launch on the gathered embedding rows, built unsplit whatever
    ``--kda-parts`` shares the token launch's heads out over, on the same weights and
    state: the outputs and the verify scratch after every row are the same bytes,
    neither launch touches the committed state, and the step tables the token launch
    writes equal the spec's. Another token in one row changes the output (negative
    control). With ``--shuffled`` both launches take AITER-shuffled dense FP8
    weights, the layout a server's dense launches read."""
    W, L = args.rows, args.verify
    U = W // L
    n = args.step_rows or U * L
    if n % L or not 0 < n <= U * L:
        raise SystemExit("--check-embed --verify L takes whole requests of L rows")
    emb, table = embedding(rank, tp, device)
    step = step_inputs(n, W, tp, device)
    # a request's committed state slot, for each of its rows
    idx = torch.arange(1, n // L + 1, dtype=torch.int32, device=device)
    idx = idx.repeat_interleave(L).contiguous()

    def make(tokens):
        return _dense_verify_runtime(
            args, W, L, emb if tokens else None, rank, tp, group, device
        )

    def run(rt, op, x, **kw):
        state = _verify_scratch(kda_state(U, tp, device)[0], U, L, tp, device)
        out = op.launch(x, res, post, comb, state=state, **kw)
        rt.advance_step()
        torch.cuda.synchronize()
        out = out if isinstance(out, tuple) else (out,)
        return tuple(t.clone() for t in out), state, _error_words(rt)

    zeros = torch.zeros(W, HIDDEN, dtype=torch.bfloat16, device=device)
    res = torch.zeros(W, HC_MULT, HIDDEN, dtype=torch.bfloat16, device=device)
    post = torch.ones(W, HC_MULT, 1, dtype=torch.float32, device=device)
    comb = torch.zeros(W, HC_MULT, HC_MULT, dtype=torch.float32, device=device)
    fresh = kda_state(U, tp, device)[0]

    rt_t, op_t = make(True)
    out_t, st_t, words_t = run(rt_t, op_t, zeros, state_idx=idx, step=step)
    ok = resident(rt_t, rank)
    kda, rows = spec_tables(step, idx, W)
    tables = torch.equal(step["slots"], kda) and torch.equal(step["rows"], rows)

    rt_d, op_d = make(False)
    x = zeros.clone()
    x[:n] = table[step["ids"]]
    out_d, st_d, words_d = run(rt_d, op_d, x, state_idx=kda)
    other = x.clone()
    other[0] = table[(step["ids"][0] + 1) % table.shape[0]]
    out_c, _, words_c = run(rt_d, op_d, other, state_idx=kda)

    same = all(_same_bytes(a, b) for a, b in zip(out_t, out_d))
    scr = _same_bytes(st_t.inter_rec, st_d.inter_rec) and _same_bytes(
        st_t.inter_conv, st_d.inter_conv
    )
    wrote = bool(torch.isfinite(st_t.inter_rec[: n // L]).all())
    kept = all(
        _same_bytes(getattr(st, f), getattr(fresh, f))
        for st in (st_t, st_d)
        for f in ("conv_state", "rec_state")
    )
    control = not all(_same_bytes(a, b) for a, b in zip(out_t, out_c))
    words = words_t + words_d + words_c
    print(
        f"rank {rank}: verify {L}: {n} of {W} rows from the tokens == the dense verify "
        f"launch on their rows: outputs {same}, verify scratch {scr} (written "
        f"{wrote}), committed state untouched {kept}; step tables == the spec's "
        f"{tables}; another token changes the output {control}; error words {words}",
        flush=True,
    )
    rt_t.close()
    rt_d.close()
    return (
        ok and same and scr and wrote and kept and tables and control and not any(words)
    )


def check_embed(args, rank, tp, group, device) -> bool:
    """The launch from the step's tokens against the dense launch on the gathered
    embedding rows (x = the row on every rank; post 1, comb 0, residual 0) on the same
    weights and state: outputs and state writes the same bytes (the outputs finite,
    no error word set: two launches that failed alike would be the same bytes as
    well), the width's rows past the step's pads; and the step tables it writes
    equal the spec's torch tables. With ``--verify`` L: the two launches in their
    verify form (``check_embed_verify``)."""
    if args.verify > 1:
        return check_embed_verify(args, rank, tp, group, device)

    def decode_state(s):
        return (s.conv_state, s.rec_state)

    rt, launches, _, ins = build(args, "embed", rank, tp, group, device)
    op, kw = launches[0]
    step = kw["step"]
    n = step["ids"].shape[0]
    _, table = embedding(rank, tp, device)
    state0 = [t.clone() for t in decode_state(kw["state"])]
    out = [t.clone() for t in op.launch(*ins, **kw)]
    torch.cuda.synchronize()
    words = _error_words(rt)
    kda, rows = spec_tables(step, kw["state_idx"], args.rows)
    tables = torch.equal(step["slots"], kda) and torch.equal(step["rows"], rows)
    ref_rt, ref_launches, _, _ = build(args, "dense", rank, tp, group, device)
    ref_op, ref_kw = ref_launches[0]
    for t, v in zip(decode_state(ref_kw["state"]), state0):
        t.copy_(v)
    x = torch.zeros(args.rows, HIDDEN, dtype=torch.bfloat16, device=device)
    x[:n] = table[step["ids"]]
    ref = ref_op.launch(x, *ins[1:], state=ref_kw["state"], state_idx=kda)
    torch.cuda.synchronize()
    words += _error_words(ref_rt)
    finite = all(bool(torch.isfinite(t.float()).all()) for t in (*out, *ref))
    same = all(_same_bytes(a, b) for a, b in zip(out, ref))
    writes = all(
        _same_bytes(a, b)
        for a, b in zip(decode_state(kw["state"]), decode_state(ref_kw["state"]))
    )
    print(
        f"rank {rank}: {n} of {args.rows} rows from the tokens == the dense launch on "
        f"their rows: outputs {same}, state writes {writes}; step tables == the "
        f"spec's {tables}; outputs finite {finite}; error words {words}",
        flush=True,
    )
    rt.close()
    ref_rt.close()
    return same and writes and tables and finite and not any(words)


def check_head(args, rank, tp, group, device) -> bool:
    """The tail's logits against a torch tail on the same input (the four streams
    rounded to bf16 as hc_post rounds them, their mean in bf16, the RMSNorm'd rows in
    bf16, the LM head, bf16 logits), which stands here for SGLang's, and against an
    f32 tail: the two values the package's check mode takes of a served tail
    (``check.tail``), held to the spec's bounds for them (``NUMERICS``). The logits
    as one value are within ``head.logits.rel`` of the torch tail's; no row is
    farther from the f32 tail than the torch tail's row is by more than
    ``head.logits_vs_fp32.rel`` of that row's distance. Every row is also within
    ``bounds_gfx942.HEAD_ROW_REL`` of the torch tail's row. ``--launches``
    back-to-back tails give the same logits; with the final norm x 1.01 the launch
    must fail ``head.logits.rel`` (negative control)."""
    import bounds_gfx942 as bounds
    import msgspec

    from sgl_amd_mono.glm53_flash.check import _by_row, _metrics
    from sgl_amd_mono.glm53_flash.gfx942.config import EPS
    from sgl_amd_mono.glm53_flash.spec import NUMERICS

    b_rel = NUMERICS.bounds["head.logits.rel"]
    b_excess = NUMERICS.bounds["head.logits_vs_fp32.rel"]
    torch.backends.cuda.matmul.allow_tf32 = False
    rt, launches, _, ins = build(args, "head", rank, tp, group, device)
    op, _ = launches[0]
    x, res, post, comb = ins
    outs = []
    for _ in range(args.launches):
        outs.append(op.launch(*ins).clone())
        rt.advance_step()
    torch.cuda.synchronize()
    repeat = all(torch.equal(outs[0], o) for o in outs)
    S = x.shape[0]
    streams = post.reshape(S, -1, 1) * x.float()[:, None] + torch.einsum(
        "sij,sih->sjh", comb, res.float()
    )

    def tail(h, bf16):
        n = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS) * op.w.g_norm.float()
        shard = (n.bfloat16().float() if bf16 else n) @ op.w.w_head.float().T
        parts = [torch.empty_like(shard) for _ in range(tp)]
        dist.all_gather(parts, shard.contiguous())
        out = torch.cat(parts, -1)
        return out.bfloat16().float() if bf16 else out

    ref = tail(streams.bfloat16().float().mean(1).bfloat16().float(), True)
    ref32 = tail(streams.mean(1), False)
    got = outs[0].float()
    rel, rel32 = _metrics(got, ref)["rel"], _metrics(got, ref32)["rel"]
    # a row's distance to the f32 tail in excess of the torch tail's, relative to the
    # torch tail's: the largest over the rows (``check.tail``)
    far = ref32.norm(dim=-1)
    eg, es = (got - ref32).norm(dim=-1) / far, (ref - ref32).norm(dim=-1) / far
    ratio = eg / es.clamp_min(torch.finfo(torch.float32).tiny)
    finite = bool(torch.isfinite(got).all())
    excess = ratio.max().item() - 1 if finite else float("inf")
    rows = _by_row(got, ref, S)
    op.w = msgspec.structs.replace(op.w, g_norm=(op.w.g_norm.float() * 1.01).bfloat16())
    bad = _metrics(op.launch(*ins).float(), ref)["rel"]
    torch.cuda.synchronize()
    caught = bad > b_rel
    print(
        f"rank {rank}: logits vs torch tail rel {rel:.3e} (the spec's bound "
        f"{b_rel}); a row's distance to the f32 tail in excess of the torch tail's "
        f"at most {excess:.3e} (the spec's bound {b_excess}); (not judged) vs f32 "
        f"tail {rel32:.3e}; {args.launches} back-to-back tails equal {repeat}; "
        f"final norm x1.01: rel {bad:.3e} (caught {caught})",
        flush=True,
    )
    held = bounds.judge_rows(
        f"rank {rank}: head at {S} rows",
        "the logits against the torch tail's, a row's relative L2",
        rows,
        bounds.HEAD_ROW_REL,
    )
    rt.close()
    return rel <= b_rel and excess <= b_excess and repeat and caught and held


def _max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


def _token_rows(tokens, device) -> tuple:
    """The layer inputs of the rows ``tokens``: [(request, token)] (None: a pad row,
    zeros), each token's drawn from its own seed."""
    parts, zero = [], None
    for tok in tokens:
        if tok is None:
            if zero is None:
                zero = tuple(torch.zeros_like(t) for t in layer_inputs(1, device, 1))
            row = zero
        else:
            r, t = tok
            row = layer_inputs(1, device, seed=1009 * (r + 1) + t)
        parts.append(row)
    return tuple(torch.cat([p[n] for p in parts]).contiguous() for n in range(4))


def check_chain(args, rank, tp, group, device) -> bool:
    """``--chain`` N verify steps of a ``kda`` or ``dense`` launch (``--verify`` L
    rows a request) against the same tokens run one decode launch a token, on the
    same weights and from the same state, bitwise. A step's rows are each request's
    next L tokens. Every row's outputs equal its token's decode outputs; the scratch
    cell after row j equals the decode state after j + 1 tokens; the launch leaves
    the committed state as it was. Then each request commits a random 1 .. L
    accepted rows (the scratch cell of the last one into its slot, as SGLang's
    commit copies it: ``update_mamba_state_after_mtp_verify``'s scatter of the step
    ``last_correct``) and the decode chain keeps its own state after as many
    tokens: the two committed states are the same bytes after every step, so a step
    after a partial acceptance starts from the state a token-by-token decode has."""
    from msgspec.structs import replace

    from sgl_amd_mono.glm53_flash.gfx942.config import KDA_DIM, KDA_HEADS, KDA_PROJ

    kind, W, L, N = args.kind, args.rows, args.verify, max(args.chain, 1)
    if kind not in ("kda", "dense") or L < 2:
        raise SystemExit("--chain takes --kind kda or dense and --verify L")
    U = W // L
    vrt, vop = _unit_runtime(args, kind, W, L, rank, tp, group, device)
    drt, dop = _unit_runtime(args, kind, W, 1, rank, tp, group, device)
    base, _ = kda_state(U, tp, device)
    P, H, D = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
    # SGLang's verify scratch: the recurrent cells NaN and the conv windows zero, so
    # that a cell nothing wrote shows
    vstate = replace(
        base,
        inter_rec=torch.full(
            (U + 1, L, H, D, D),
            float("nan"),
            dtype=base.rec_state.dtype,
            device=device,
        ),
        inter_conv=torch.zeros(U + 1, L, 3, 3 * P, dtype=torch.bfloat16, device=device),
    )
    # the decode chain's committed state, and the one its launches run ahead on
    dstate = replace(
        base, conv_state=base.conv_state.clone(), rec_state=base.rec_state.clone()
    )
    ahead = replace(
        base, conv_state=base.conv_state.clone(), rec_state=base.rec_state.clone()
    )

    def slots(units, rows_a_unit):
        idx = torch.zeros(W, dtype=torch.int32, device=device)
        idx[: units * rows_a_unit] = torch.arange(
            1, units + 1, device=device
        ).repeat_interleave(rows_a_unit)
        return idx

    vidx, didx = slots(U, L), slots(U, 1)
    gen = torch.Generator().manual_seed(78)
    done, lens = [0] * U, [0] * (L + 1)
    used = slice(1, U + 1)
    bad = {"outputs": 0, "scratch": 0, "committed": 0, "touched": 0}
    first_bad = None
    t0 = time.perf_counter()

    def run(op, rt, ins, **kw):
        out = op.launch(*ins, **kw)
        rt.advance_step()
        torch.cuda.synchronize()
        words = _error_words(rt)
        if any(words):
            print(f"rank {rank}: error words {words}", flush=True)
            return None
        return tuple(t.clone() for t in out)

    for n in range(N):
        rows = [(u, done[u] + j) for u in range(U) for j in range(L)]
        ins = _token_rows(rows + [None] * (W - U * L), device)
        vstate.inter_rec.fill_(float("nan"))
        vstate.inter_conv.zero_()
        kept = (vstate.conv_state.clone(), vstate.rec_state.clone())
        vout = run(vop, vrt, ins, state=vstate, state_idx=vidx)
        if vout is None:
            return False
        if not (
            _same_bytes(vstate.conv_state, kept[0])
            and _same_bytes(vstate.rec_state, kept[1])
        ):
            bad["touched"] += 1
        ahead.conv_state.copy_(dstate.conv_state)
        ahead.rec_state.copy_(dstate.rec_state)
        after = []
        for j in range(L):
            toks = [(u, done[u] + j) for u in range(U)]
            dins = _token_rows(toks + [None] * (W - U), device)
            dout = run(dop, drt, dins, state=ahead, state_idx=didx)
            if dout is None:
                return False
            vrows = [u * L + j for u in range(U)]
            if not all(_same_bytes(v[vrows], d[:U]) for v, d in zip(vout, dout)):
                bad["outputs"] += 1
            if not (
                _same_bytes(vstate.inter_rec[:U, j], ahead.rec_state[used])
                and _same_bytes(vstate.inter_conv[:U, j], ahead.conv_state[used])
            ):
                bad["scratch"] += 1
            after.append(
                (ahead.conv_state[used].clone(), ahead.rec_state[used].clone())
            )
        for u in range(U):
            a = int(torch.randint(1, L + 1, (1,), generator=gen))
            lens[a] += 1
            vstate.conv_state[u + 1] = vstate.inter_conv[u, a - 1]
            vstate.rec_state[u + 1] = vstate.inter_rec[u, a - 1]
            dstate.conv_state[u + 1] = after[a - 1][0][u]
            dstate.rec_state[u + 1] = after[a - 1][1][u]
            done[u] += a
        if not (
            _same_bytes(vstate.conv_state[used], dstate.conv_state[used])
            and _same_bytes(vstate.rec_state[used], dstate.rec_state[used])
        ):
            bad["committed"] += 1
        if first_bad is None and any(bad.values()):
            first_bad = n + 1
    ok = not any(bad.values())
    fits = resident(vrt, rank)
    print(
        f"rank {rank}: {kind} at {W} rows: {N} verify steps of {L} rows a request "
        f"against one decode launch a token ({N * L} decode launches): rows' outputs "
        f"differ in {bad['outputs']} (step, row)s, scratch cells in {bad['scratch']}, "
        f"the committed state after a step in {bad['committed']} steps, the launch "
        f"touched the committed state in {bad['touched']}; first step with a "
        f"difference: {first_bad}; tokens committed a request {done}, accepted "
        f"lengths 1 .. {L}: {lens[1:]}; {time.perf_counter() - t0:.1f} s; ok {ok}",
        flush=True,
    )
    vrt.close()
    drt.close()
    return ok and fits


def check_verify(args, rank, tp, group, device) -> bool:
    """An MTP verify launch (``--verify`` rows a request, ``--rows`` wide: whole
    requests, then pad rows) against the requests' draft tokens run one decode
    launch a token, on the same weights, inputs and state: each row's output is its
    token's decode output, and the verify scratch after token j the state after
    j + 1 decode launches, byte for byte (a zero's sign included); the committed
    state is unchanged."""
    from msgspec.structs import replace

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.glm53_flash.gfx942.config import KDA_DIM, KDA_HEADS, KDA_PROJ
    from sgl_amd_mono.glm53_flash.gfx942.kernel import FlashBuild
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashLayerOp, FlashRuntime

    kind, L, W = args.kind, args.verify, args.rows
    if kind != "kda":
        raise SystemExit("--verify alone takes --kind kda")
    assert 2 <= L <= W
    R = W // L
    # the decode launches at the verify launch's width: the requests' rows, then pads
    DW = W

    def runtime(rows, verify):
        key = FlashBuild(
            rows=rows,
            tp=tp,
            launches_per_step=1,
            **moe_key(tp, rows),
            kda=True,
            verify=verify,
            kda_parts=args.kda_parts,
            expert_fp8=True,
            stop=False,
        )
        rt = FlashRuntime(key, rank, group, device)
        rt.set_deadline(args.deadline)
        return rt

    vrt, drt = runtime(W, L), runtime(DW, 1)
    ffn = ffn_weights(rank, tp, device)
    attn = kda_weights(rank, tp, device)
    vop = FlashLayerOp(vrt, ffn, 0, kda=attn)
    dop = FlashLayerOp(drt, ffn, 0, kda=attn)
    x, res, post, comb = layer_inputs(W, device)
    ins = (x, res, post, comb)

    def rows_of(t, j):
        """Decode step j's input rows: request r's row r * L + j, then pads."""
        out = torch.zeros((DW,) + tuple(t.shape[1:]), dtype=t.dtype, device=device)
        out[:R] = t[[r * L + j for r in range(R)]]
        return out

    def run(op, rt, ins, **kw):
        out = op.launch(*ins, **kw)
        rt.advance_step()
        torch.cuda.synchronize()
        words = rt.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1].tolist()
        if any(words):
            print(f"rank {rank}: error words {words}", flush=True)
            return None
        return tuple(t.clone() for t in out)

    ok = True
    P, H, D = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
    state, _ = kda_state(R, tp, device)
    inter_rec = torch.full(
        (R + 1, L, H, D, D), float("nan"), dtype=torch.float32, device=device
    )
    inter_conv = torch.zeros(R + 1, L, 3, 3 * P, dtype=torch.bfloat16, device=device)
    vstate = replace(
        state,
        conv_state=state.conv_state.clone(),
        rec_state=state.rec_state.clone(),
        inter_rec=inter_rec,
        inter_conv=inter_conv,
    )
    vidx = torch.zeros(W, dtype=torch.int32, device=device)
    vidx[: R * L] = torch.arange(1, R + 1, device=device).repeat_interleave(L)
    vout = run(vop, vrt, ins, state=vstate, state_idx=vidx)
    dstate = replace(
        state,
        conv_state=state.conv_state.clone(),
        rec_state=state.rec_state.clone(),
    )
    didx = torch.zeros(DW, dtype=torch.int32, device=device)
    didx[:R] = torch.arange(1, R + 1, device=device)
    if vout is None:
        return False
    for name in ("conv_state", "rec_state"):
        same = _same_bytes(getattr(vstate, name), getattr(state, name))
        ok &= same
        print(f"rank {rank}: verify keeps the committed {name}: {same}")
    for j in range(L):
        dins = tuple(rows_of(t, j) for t in ins)
        dout = run(dop, drt, dins, state=dstate, state_idx=didx)
        if dout is None:
            return False
        rows = [r * L + j for r in range(R)]
        for n, (v, d) in enumerate(zip(vout, dout)):
            # as bytes, and as numbers: a NaN on both sides is the same bytes too
            same, diff = _same_bytes(v[rows], d[:R]), _max_diff(v[rows], d[:R])
            ok &= same and diff == 0.0
            if not same or diff:
                print(
                    f"rank {rank}: token {j} output {n}: the same bytes {same}, "
                    f"largest difference {diff}"
                )
        # the request's scratch row is its batch position r (slot r + 1)
        pairs = (
            (inter_rec[:R, j], dstate.rec_state[1 : R + 1]),
            (inter_conv[:R, j], dstate.conv_state[1 : R + 1]),
        )
        same = [_same_bytes(a, b) for a, b in pairs]
        dr, dc = (_max_diff(a, b) for a, b in pairs)
        ok &= all(same) and dr == 0.0 and dc == 0.0
        print(
            f"rank {rank}: token {j} scratch state diff {dr}, conv {dc}; the same "
            f"bytes {same}"
        )
    print(f"rank {rank}: verify vs {L} decode launches ok {ok}", flush=True)
    return ok


def check_state_bf16(args, rank, tp, group, device) -> bool:
    """A KDA launch on a bf16 recurrent state (``FlashBuild.state_bf16``) against
    the f32 launch on the same values (the f32 state rounded to bf16 first), at the
    same width; ``--kind`` ``kda``, ``dense`` (KDA and the dense MLP) or ``embed``
    (the dense layer 0 from the step's tokens); a decode launch, or with ``--verify``
    a verify launch: equal outputs and conv state (with ``--verify`` conv windows),
    and the bf16 launch's written recurrent state (with ``--verify`` its verify
    scratch) equal to the f32 launch's rounded to bf16."""
    from msgspec.structs import replace

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.glm53_flash.gfx942.config import (
        KDA_DIM,
        KDA_HEADS,
        KDA_PROJ,
    )
    from sgl_amd_mono.glm53_flash.gfx942.kernel import FlashBuild
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashLayerOp, FlashRuntime

    kind, W, L = args.kind, args.rows, max(args.verify, 1)
    if kind not in ("kda", "dense", "embed"):
        raise SystemExit("--check-state-bf16 takes --kind kda, dense or embed")
    dense = kind != "kda"
    R = W // L
    P, H, D = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
    ffn = dense_weights(rank, tp, device) if dense else ffn_weights(rank, tp, device)
    attn = kda_weights(rank, tp, device)
    emb = embedding(rank, tp, device)[0] if kind == "embed" else None
    ins = layer_inputs(W, device)
    if kind == "embed":
        x, res, post, comb = ins
        ins = (torch.zeros_like(x), torch.zeros_like(res), torch.ones_like(post))
        ins += (torch.zeros_like(comb),)
    base, _ = kda_state(W, tp, device)
    rec16 = base.rec_state.bfloat16()
    idx = torch.zeros(W, dtype=torch.int32, device=device)
    if L > 1:
        idx[: R * L] = torch.arange(1, R + 1, device=device).repeat_interleave(L)
    else:
        idx[:] = torch.arange(1, W + 1, device=device)
    runs = {}
    for bf16, rec in ((False, rec16.float()), (True, rec16)):
        key = FlashBuild(
            rows=W,
            tp=tp,
            launches_per_step=1,
            **(dict(inter=GLOBAL_INTER // tp) if dense else moe_key(tp, W)),
            kda=True,
            state_bf16=bf16,
            dense=dense,
            tokens=kind == "embed",
            verify=L,
            kda_parts=args.kda_parts,
            expert_fp8=not dense,
            stop=False,
        )
        rt = FlashRuntime(key, rank, group, device)
        rt.set_deadline(args.deadline)
        state = replace(base, conv_state=base.conv_state.clone(), rec_state=rec.clone())
        if L > 1:
            state = replace(
                state,
                inter_rec=torch.full(
                    (R + 1, L, H, D, D), float("nan"), dtype=rec.dtype, device=device
                ),
                inter_conv=torch.zeros(
                    R + 1, L, 3, 3 * P, dtype=torch.bfloat16, device=device
                ),
            )
        # an embed launch writes the step's tables: each side its own copy
        step = step_inputs(W, W, tp, device) if kind == "embed" else None
        out = FlashLayerOp(rt, ffn, 0, kda=attn, embedding=emb).launch(
            *ins, state=state, state_idx=idx, step=step
        )
        rt.advance_step()
        torch.cuda.synchronize()
        words = rt.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1].tolist()
        if any(words):
            print(f"rank {rank}: bf16 {bf16}: error words {words}", flush=True)
            return False
        # the bf16-state build is a kernel of its own: it must fit as well
        if not resident(rt, rank):
            return False
        runs[bf16] = (tuple(t.clone() for t in out), state, rt)
    (f_out, f_st, _), (b_out, b_st, _) = runs[False], runs[True]
    ok = True
    for n, (a, b) in enumerate(zip(f_out, b_out)):
        same = torch.equal(a, b)
        ok &= same
        print(f"rank {rank}: output {n} equal {same}")
    pairs = [("conv_state", f_st.conv_state, b_st.conv_state)]
    if L > 1:
        pairs += [
            ("rec_state (unchanged)", rec16, b_st.rec_state),
            ("inter_rec", f_st.inter_rec[:R].bfloat16(), b_st.inter_rec[:R]),
            ("inter_conv", f_st.inter_conv[:R], b_st.inter_conv[:R]),
        ]
    else:
        changed = not torch.equal(b_st.rec_state[1 : W + 1], rec16[1 : W + 1])
        ok &= changed
        print(f"rank {rank}: the bf16 launch wrote its rows' state {changed}")
        pairs.append(("rec_state", f_st.rec_state.bfloat16(), b_st.rec_state))
    for name, a, b in pairs:
        same = torch.equal(a, b)
        ok &= same
        print(f"rank {rank}: {name} equal {same}")
    print(
        f"rank {rank}: bf16 state vs f32 state ({kind}, {W} rows, verify {L}) ok {ok}"
    )
    for _, _, rt in runs.values():
        rt.close()
    return ok


def _kernel_name(launch) -> str:
    """The name of the kernel a compiled launch runs, as the module FlyDSL keeps of
    it calls it, or "" when it names none. The name carries the build (the rows, the
    TP size, what the launch holds, a verify launch's rows a request and the CTAs
    its KDA head is shared out over), which a check's arguments alone do not: the
    head is shared out only where the launch has a verify head. The module names
    the kernel in the Itanium form ``_ZN5aiter<length><name>E``."""
    compiled = getattr(launch, "_last_compiled", None)
    text = getattr(compiled[1], "ir", "") if compiled else ""
    mark = "@_ZN5aiter"
    at = text.find(mark)
    if at < 0:
        return ""
    begin = end = at + len(mark)
    while end < len(text) and text[end].isdigit():
        end += 1
    return text[end : end + int(text[begin:end])] if end > begin else ""


def resident(rt, rank: int) -> bool:
    """The runtime's compiled launch fits a resident workgroup on gfx942 (64 KB of
    LDS, 256 vector registers and accumulators, no stack): the builder's own check,
    on the code this process loaded. A check that calls it does so once its launch
    is compiled; it is also where a run says which kernel it built."""
    from sgl_amd_mono.glm53_flash.gfx942.kernel import assert_resident

    try:
        got = assert_resident(rt.launch)
    except AssertionError as e:
        print(f"rank {rank}: {e}", flush=True)
        return False
    print(f"rank {rank}: resident launch {got}", flush=True)
    name = _kernel_name(rt.launch)
    if name:
        print(f"rank {rank}: the launch's kernel is {name}", flush=True)
    return True


def _error_words(rt) -> list:
    from sgl_amd_mono.common import guard

    return rt.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1].tolist()


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal bit for bit (a NaN equals the same NaN)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def check_twice(args, rank, tp, group, device) -> bool:
    """A step of ``--layers`` launches of one kind run twice from the same inputs and
    the same state: the outputs and every state write are the same
    bytes, with no error word set. With ``--verify`` L (``kda`` or ``dense``): one
    verify launch of L rows a request, its verify scratch the writes."""
    if args.verify > 1:
        kind, W, L = args.kind, args.rows, args.verify
        if kind not in ("kda", "dense"):
            raise SystemExit("--check-twice --verify takes --kind kda or dense")
        rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
        order = list(range(W // L))
        runs = [_run_units(rt, op, kind, W, L, tp, device, order) for _ in range(2)]
        (out_a, held_a, words_a), (out_b, held_b, words_b) = runs
        outs = all(torch.equal(a, b) for a, b in zip(out_a, out_b))
        # as bytes: the scratch row past the requests keeps its NaN fill
        writes = all(_same_bytes(a, b) for a, b in zip(held_a, held_b))
        # the scratch starts as NaN (recurrent) and zeros (conv): a write changes it
        wrote = bool(torch.isfinite(held_a[0][: W // L]).all()) and bool(
            (held_a[1][: W // L] != 0).any()
        )
        finite = bool(torch.isfinite(out_a[0].float()).all())
        ok = resident(rt, rank) and not any(words_a) and not any(words_b)
        print(
            f"rank {rank}: {kind} at {W} rows (verify {L}) twice: outputs equal "
            f"{outs}, writes equal {writes} (wrote {wrote}), finite {finite}; error "
            f"words {words_a} {words_b}",
            flush=True,
        )
        rt.close()
        return ok and outs and writes and wrote and finite
    rt, launches, held, ins = build(
        args, args.kind, rank, tp, group, device, args.layers
    )
    saved = [t.clone() for t in held]
    runs = []
    for _ in range(2):
        for t, v in zip(held, saved):
            t.copy_(v)
        out = run_step(args.kind, launches, ins)
        rt.advance_step()
        torch.cuda.synchronize()
        if any(_error_words(rt)):
            print(f"rank {rank}: error words {_error_words(rt)}", flush=True)
            return False
        runs.append(([t.clone() for t in out], [t.clone() for t in held]))
    (out_a, held_a), (out_b, held_b) = runs
    outs = all(torch.equal(a, b) for a, b in zip(out_a, out_b))
    writes = all(torch.equal(a, b) for a, b in zip(held_a, held_b))
    wrote = not held or any(not torch.equal(a, b) for a, b in zip(held_a, saved))
    finite = bool(torch.isfinite(out_a[0].float()).all())
    ok = resident(rt, rank)
    print(
        f"rank {rank}: {args.kind} at {args.rows} rows twice: outputs equal {outs}, "
        f"writes equal {writes} (wrote {wrote}), finite {finite}",
        flush=True,
    )
    rt.close()
    return ok and outs and writes and wrote and finite


# --fail-stop: the first step's deadline, for a rank's first launch on buffers nothing
# has touched. After it the rank whose stall is armed takes --deadline, and its peers
# keep this one: far longer than the test lets a peer take to stop
FIRST_STEP_DEADLINE_S = 60.0


def _no_core() -> None:
    """Keep this rank's deliberate GPU fault from dumping a core, whatever the host's
    ``core_pattern``; refuse to run where that fails."""
    import ctypes

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE = 4
        raise SystemExit(
            f"prctl(PR_SET_DUMPABLE, 0) failed: errno {ctypes.get_errno()}"
        )


def check_fail_stop(args, rank, tp, group, device) -> bool:
    """The fail-stop test's worker: the verify launch of ``--kind`` (``kda`` or
    ``dense``) built as a server builds it, a failed wait stopping the launch
    (``stop=True``), runs ``--launches`` steps and prints "rank r completed n" after
    each. With ``SGLANG_AMD_MONO_FAULT_INJECT=rank:site:after`` that rank's wait at
    ``site`` stalls from step ``after`` on: its deadline passes, it flags every peer
    and the launch stops on every rank, so no rank prints that step and no process
    outlives it. The kernels are compiled and the first step runs under
    FIRST_STEP_DEADLINE_S on every rank, so that a deadline times a step and never a
    peer's compile or first launch. After it a rank whose stall is armed within the
    run takes ``--deadline``, and every other rank keeps FIRST_STEP_DEADLINE_S: a
    peer that ends soon after the stalled rank was stopped by that rank's flag, and
    one that the flag did not reach ends on its own deadline, most of
    FIRST_STEP_DEADLINE_S later, which the test tells apart. Not for torchrun, which
    kills the siblings of a worker that fails and so would hide a rank that hung:
    the test starts one process a rank."""
    from sgl_amd_mono.common import guard

    kind, W, L = args.kind, args.rows, args.verify
    if kind not in ("kda", "dense") or L <= 1:
        raise SystemExit("--fail-stop takes --kind kda or dense with --verify")
    _no_core()
    fault = guard.fault_injection(rank)
    armed = fault is not None and fault[1] < args.launches
    rt, op = _unit_runtime(
        args, kind, W, L, rank, tp, group, device, stop=True, fault=fault
    )
    rt.precompile()
    rt.set_deadline(FIRST_STEP_DEADLINE_S)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    order = list(range(W // L))
    for n in range(args.launches):
        _, _, words = _run_units(rt, op, kind, W, L, tp, device, order)
        if n == 0:
            dist.barrier(group=group)
            if armed:
                rt.set_deadline(args.deadline)
        print(f"rank {rank} completed {n}: error words {words}", flush=True)
        if any(words):
            return False
    ok = resident(rt, rank)
    print(f"rank {rank}: finished {args.launches} steps", flush=True)
    rt.close()
    return ok


def _unit_runtime(
    args, kind, rows, verify, rank, tp, group, device, stop=False, fault=None
):
    """A runtime and op of ``kind`` (``ffn``, ``kda``, ``dense`` or ``head``) at
    ``rows`` rows, ``verify`` rows a request (1: decode). ``stop``: a failed wait
    stops the launch, as in a server's (the checks read the error words instead, so
    theirs returns). ``fault``: this rank's test fault injection, (site, after)."""
    from sgl_amd_mono.glm53_flash.gfx942.kernel import FlashBuild
    from sgl_amd_mono.glm53_flash.gfx942.runner import (
        FlashHeadOp,
        FlashLayerOp,
        FlashRuntime,
    )

    kda, dense, head = kind in ("kda", "dense"), kind == "dense", kind == "head"
    key = FlashBuild(
        rows=rows,
        tp=tp,
        launches_per_step=1,
        **(dict(inter=GLOBAL_INTER // tp) if dense or head else moe_key(tp, rows)),
        kda=kda,
        dense=dense,
        dense_shuffled=dense and args.shuffled,
        head=head,
        verify=verify if kda else 1,
        kda_parts=args.kda_parts,
        expert_fp8=not dense and not head,
        stop=stop,
        **({} if fault is None else dict(fault_site=fault[0], fault_after=fault[1])),
    )
    rt = FlashRuntime(key, rank, group, device)
    rt.set_deadline(args.deadline)
    if head:
        return rt, FlashHeadOp(rt, head_weights(rank, tp, device))
    if dense:
        ffn = dense_weights(rank, tp, device, args.shuffled)
    else:
        ffn = ffn_weights(rank, tp, device)
    attn = kda_weights(rank, tp, device) if kda else None
    return rt, FlashLayerOp(rt, ffn, 0, kda=attn)


def _run_units(
    rt, op, kind, rows, L, tp, device, order, others=None, pool=0, shape=None
):
    """One launch of ``rows`` rows whose unit (a request's ``L`` rows; a row when L
    is 1) at position p is unit ``order[p]`` of the reference inputs and KDA state
    slots; the rows past the whole units are pads. ``others``: a seed that replaces
    the inputs of every row outside unit 0. ``pool``: the rows the reference inputs
    and state are drawn for (launches of different widths take theirs from the same
    draw). ``shape``: maps the drawn (x, residual, post, comb) to the launch's.
    Returns (outputs, decode state or verify scratch tensors, error words)."""
    ins, kw, held = _unit_args(kind, rows, L, tp, device, order, others, pool, shape)
    out = op.launch(*ins, **kw)
    rt.advance_step()
    torch.cuda.synchronize()
    out = out if isinstance(out, tuple) else (out,)
    return tuple(t.clone() for t in out), held, _error_words(rt)


def _unit_args(kind, rows, L, tp, device, order, others=None, pool=0, shape=None):
    """``_run_units``' launch arguments: (the inputs, the state keywords, the decode
    state or verify scratch tensors the launch writes)."""
    from msgspec.structs import replace

    from sgl_amd_mono.glm53_flash.gfx942.config import KDA_DIM, KDA_HEADS, KDA_PROJ

    U = len(order)
    src = [u * L + j for u in order for j in range(L)]
    drawn = max(rows, U * L, pool)
    ref = layer_inputs(drawn, device)
    if shape is not None:
        ref = shape(*ref)
    alt = layer_inputs(drawn, device, seed=others or 0)
    keep = [p * L + j for p, u in enumerate(order) if u == 0 for j in range(L)]
    ins = []
    for n, (t, a) in enumerate(zip(ref, alt)):
        t = t / tp if kind == "ffn" and n == 0 else t
        v = t[:rows].clone()
        v[: U * L] = t[src]
        if others is not None:
            a = a / tp if kind == "ffn" and n == 0 else a
            w = a[:rows].clone().to(v.dtype)
            w[keep] = v[keep]
            v = w
        ins.append(v.contiguous())
    kw, held = {}, []
    if kind in ("kda", "dense"):
        P, H, D = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
        state, _ = kda_state(max(U, pool // L), tp, device)
        idx = torch.zeros(rows, dtype=torch.int32, device=device)
        idx[: U * L] = torch.tensor(
            [u + 1 for u in order], device=device
        ).repeat_interleave(L)
        if L > 1:
            state = replace(
                state,
                inter_rec=torch.full(
                    (U + 1, L, H, D, D),
                    float("nan"),
                    dtype=torch.float32,
                    device=device,
                ),
                inter_conv=torch.zeros(
                    U + 1, L, 3, 3 * P, dtype=torch.bfloat16, device=device
                ),
            )
            held = [state.inter_rec, state.inter_conv]
        else:
            held = [state.conv_state, state.rec_state]
        kw = {"state": state, "state_idx": idx}
    return ins, kw, held


def check_rows(args, rank, tp, group, device) -> bool:
    """A row's result depends only on its own inputs and state: a launch of ``ffn``,
    ``kda``, ``dense`` or ``head`` at ``--rows`` (with ``--verify`` L: units of L rows
    a request, then pad rows) is run on its units in order, then with every row
    outside unit 0 (the pad rows included) replaced, then with the units in reverse
    order. Unit 0's outputs and state writes are the same bytes whatever the other
    rows hold, and every unit's are the same bytes at its other position; the
    replaced rows' outputs do change (the replacement took effect)."""
    kind, W, L = args.kind, args.rows, max(args.verify, 1)
    if kind not in ("ffn", "kda", "dense", "head"):
        raise SystemExit("--check-rows takes --kind ffn, kda, dense or head")
    if kind in ("ffn", "head"):
        L = 1
    U = W // L - (args.pad_rows + L - 1) // L
    rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
    order = list(range(U))
    base, held0, words = _run_units(rt, op, kind, W, L, tp, device, order)
    ok = resident(rt, rank) and not any(words)
    rows0 = list(range(L))
    # every other row replaced
    got, held, words = _run_units(rt, op, kind, W, L, tp, device, order, others=41)
    same = all(torch.equal(a[rows0], b[rows0]) for a, b in zip(base, got))
    moved = W == L or not torch.equal(base[0][L:], got[0][L:])
    if L > 1:  # the verify scratch row of unit 0 (its batch position)
        writes = all(torch.equal(a[0], b[0]) for a, b in zip(held0, held))
    else:  # unit 0's state slot
        writes = all(torch.equal(a[1], b[1]) for a, b in zip(held0, held))
    ok = ok and same and writes and moved and not any(words)
    print(
        f"rank {rank}: {kind} at {W} rows (units of {L}, {U} whole): unit 0 with the "
        f"other rows replaced: outputs equal {same}, writes equal {writes}; the "
        f"replaced rows changed {moved}; error words {words}",
        flush=True,
    )
    if U > 1:
        rev = order[::-1]
        got, held, words = _run_units(rt, op, kind, W, L, tp, device, rev)
        same, writes = True, True
        for p, u in enumerate(rev):
            a_rows = [u * L + j for j in range(L)]
            b_rows = [p * L + j for j in range(L)]
            same &= all(torch.equal(a[a_rows], b[b_rows]) for a, b in zip(base, got))
            if L > 1:
                writes &= all(torch.equal(a[u], b[p]) for a, b in zip(held0, held))
        if L == 1:
            writes = all(torch.equal(a, b) for a, b in zip(held0, held))
        ok = ok and same and writes and not any(words)
        print(
            f"rank {rank}: {kind} at {W} rows: units in reverse order: each unit's "
            f"outputs equal {same}, writes equal {writes}; error words {words}",
            flush=True,
        )
    rt.close()
    return ok


def check_widths(args, rank, tp, group, device) -> bool:
    """The units (a request's rows; a row) the two widths of ``--check-widths A,B``
    share come out the same bytes at both, on the same inputs and state (drawn once,
    for the larger width): a row's result does not depend on how many rows share the
    step. The launch's four outputs are reported apart (x, residual, post, comb). So
    do what those units write: a request's verify scratch rows, a row's state slot."""
    kind, L = args.kind, max(args.verify, 1)
    if kind in ("ffn", "head"):
        L = 1
    widths = [int(v) for v in args.check_widths.split(",")]
    n = min(widths) // L * L
    outs, writes, ok = [], [], True
    for W in widths:
        rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
        order = list(range(W // L))
        out, held, words = _run_units(
            rt, op, kind, W, L, tp, device, order, pool=max(widths)
        )
        ok = ok and not any(words)
        outs.append([t[:n] for t in out])
        # a request's scratch rows are at its place in the step; a row's state is in
        # the slot after the padding slot's
        writes.append([t[: n // L] if L > 1 else t[1 : n + 1] for t in held])
        rt.close()
    same = [_same_bytes(a, b) for a, b in zip(*outs)]
    wrote = [_same_bytes(a, b) for a, b in zip(*writes)]
    diff = [_max_diff(a, b) for a, b in zip(*outs)]
    rows = [sum(int(torch.equal(a[r], b[r])) for r in range(n)) for a, b in zip(*outs)]
    print(
        f"rank {rank}: {kind} rows 0 .. {n - 1} at widths {args.check_widths}: outputs "
        f"the same bytes {same} (rows equal {rows} of {n}; largest difference {diff}); "
        f"their writes the same bytes {wrote}",
        flush=True,
    )
    return ok and all(same) and all(wrote)


# ``--check-saturated``: where ``saturated_weights`` puts the decay gate
# pre-activation exp(A_log) x dt_bias of a head's still channels (in turn): past the
# overflow of the f32 exp (1 + exp(88.73) is +inf) in the heads 0 modulo 4, short of it
# in the heads 2 modulo 4; and the stream and the bias of the saturated FFN mHC post
SAT_OVER = (-89.0, -100.0, -300.0, -3000.0)
SAT_EDGE = (-88.0, -80.0, -60.0, -40.0)
SAT_POST = (1, -300.0)
# every SAT_STEP-th channel of a head is a still one
SAT_STEP = 4
# the shared expert's leg (``check_act``): its first gate block's scales times
# SAT_SHARED; a gate below SAT_GATE is past the overflow whatever bf16 value next to
# it a sum rounds to (the overflow is at -88.72, bf16 values there lie 0.5 apart).
# From SAT_GATE up to SAT_BAND the gates are counted apart: next to the overflow,
# and above it (to -87.34) where 1 + exp(-gate) is finite and its reciprocal is
# below the smallest normal f32; ``check_act``'s own comparisons hold them
SAT_SHARED = 1000.0
SAT_GATE = -100.0
SAT_BAND = -87.0


def saturated_weights(ffn, attn, tp: int):
    """The weights of ``--check-saturated``, from a layer's random ones.
    Attention: in the heads 0, 1 and 2 modulo 4 every fourth channel is held still,
    its k conv weights and its f_b row 0: its key is 0, so its column of the
    recurrent state is the committed column times the channel's decay a step, and
    its decay gate pre-activation is exp(A_log) x dt_bias. ``dt_bias`` puts that at
    ``SAT_OVER`` (the head's still channels in turn) in the heads 0 modulo 4 and at
    ``SAT_EDGE`` in the heads 2 modulo 4; the heads 1 modulo 4 keep theirs.
    FFN: the mHC post bias of stream ``SAT_POST[0]`` is ``SAT_POST[1]``.
    Returns (FFN weights, attention weights, decay): SGLang's decay of every channel
    whose f_b output is 0, exp(lower_bound x sigmoid(exp(A_log) x dt_bias)), in f32 on
    the CPU, [H, 128]."""
    from msgspec.structs import replace

    from sgl_amd_mono.glm53_flash.gfx942.config import (
        KDA_DIM,
        KDA_LOWER_BOUND,
        KDA_PROJ,
    )

    P, KD = KDA_PROJ // tp, KDA_DIM
    c = torch.arange(P)
    h, k = c // KD, c % KD
    still = (h % 4 != 3) & (k % SAT_STEP == 0)
    amp = torch.exp(attn.a_log.cpu())[h]
    dt = attn.dt_bias.cpu().clone()
    for head, zs in ((0, SAT_OVER), (2, SAT_EDGE)):
        z = torch.tensor(zs)[(k // SAT_STEP) % len(zs)]
        at = still & (h % 4 == head)
        dt[at] = (z / amp)[at]
    decay = torch.exp(KDA_LOWER_BOUND * torch.sigmoid(amp * dt)).view(-1, KD)
    dev = attn.dt_bias.device
    w_fb, conv_w = attn.w_fb.clone(), attn.conv_w.clone()
    w_fb[still.to(dev)] = 0
    conv_w[P : 2 * P][still.to(dev)] = 0  # q | k | v, [3P, taps]
    base = ffn.hc_base.clone()
    base[HC_MULT + SAT_POST[0]] = SAT_POST[1]
    return (
        replace(ffn, hc_base=base),
        replace(attn, w_fb=w_fb, conv_w=conv_w, dt_bias=dt.to(dev)),
        decay,
    )


def still_columns(got, init, decay, what: str) -> bool:
    """``--check-saturated``'s comparison of the recurrent state a launch wrote,
    ``got`` [units, H, 128 (v), 128 (k)] (a verify launch: [units, steps, H, 128,
    128], the state after each step), with the committed state ``init`` [units, H,
    128, 128] and SGLang's decays ``decay`` [H, 128] (``saturated_weights``): a still
    channel's column is the committed column times the decay a step. Bit for bit in
    the heads 0 and 2 modulo 4, where the decay must be 1; in the heads 1 modulo 4,
    whose columns must have changed, every value within
    ``bounds_gfx942.STILL_DECAY_REL`` of it, relative to it."""
    import bounds_gfx942 as bounds

    H, KD = decay.shape
    dk = decay.to(got.device).view(1, H, 1, KD)
    if got.dim() == 5:
        steps = torch.arange(1, got.shape[1] + 1, device=got.device)
        init = init[:, None].expand_as(got)
        want = init * dk[:, None] ** steps.view(1, -1, 1, 1, 1)
    else:
        want = init * dk
    heads = torch.arange(H, device=got.device)
    col = torch.arange(0, KD, SAT_STEP, device=got.device)

    def sel(t, hs, cs):
        return t[..., hs, :, :][..., cs]

    ok = True
    for name, head, zs in (
        ("past the overflow", 0, SAT_OVER),
        ("short of the overflow", 2, SAT_EDGE),
    ):
        hs = heads[heads % 4 == head]
        one, kept, nans = [], [], 0
        for i in range(len(zs)):
            cs = col[(col // SAT_STEP) % len(zs) == i]
            one.append(bool((sel(dk, hs, cs) == 1).all()))
            kept.append(torch.equal(sel(got, hs, cs), sel(init, hs, cs)))
            nans += int(torch.isnan(sel(got, hs, cs)).sum())
        ok = ok and all(one) and all(kept)
        print(
            f"{what}: still channels {name} {zs}: SGLang's decay is 1 {one}, the "
            f"state is kept {kept} ({nans} NaN)",
            flush=True,
        )
    hs = heads[heads % 4 == 1]
    a, b, c = sel(got, hs, col), sel(want, hs, col), sel(init, hs, col)
    moved = not torch.equal(a, c)
    worst = float(((a - b).abs() / b.abs().clamp_min(1e-30)).max())
    bound = bounds.STILL_DECAY_REL
    if bound is None:
        print(
            f"{what}: still channels that decay: the state against the committed one "
            "times SGLang's decay a step: the largest relative difference of a "
            f"value {worst:.3e}, changed {moved}; NOT JUDGED: no bound is set for it "
            "(bounds_gfx942.py), and the check fails",
            flush=True,
        )
        return False
    close = worst <= bound
    print(
        f"{what}: still channels that decay: the state is the committed one times "
        f"SGLang's decay a step within {bound:g} {close} (largest relative "
        f"difference {worst:.3e}), changed {moved}",
        flush=True,
    )
    return ok and close and moved


def check_saturated(args, rank, tp, group, device) -> bool:
    """Gate pre-activations past the overflow of the f32 exp, where the kernel's
    division has an infinite divisor (1 + exp(-x) is +inf for x < -88.72): SGLang's
    sigmoid there is 0 and its KDA decay exp(lower_bound x 0) is 1. A ``kda`` or
    ``dense`` launch (with ``--verify`` L a verify launch) on the weights of
    ``saturated_weights``, the attention's and the FFN's each in a launch of its own:
    - attention: the recurrent state the launch writes (a decode launch: the state;
      a verify launch: every step of the verify scratch) holds in a still channel's
      column the committed column times SGLang's decay a step (``still_columns``):
      kept bit for bit past the overflow as short of it;
    - FFN: the post of the stream whose bias is -300 is 0, the other streams' are not;
    - every output and write of both launches is finite, with no error word set.
    A division that gives a NaN for an infinite divisor fails the heads past the
    overflow and the post, and passes the heads short of it.

    An ``ffn`` launch (``--ep``): the shared expert's gates past the overflow, where
    its SiLU's quotient has an infinite divisor, against a server's own two kernels
    (``check_act`` with ``saturated``)."""
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashLayerOp

    kind, W, L = args.kind, args.rows, max(args.verify, 1)
    if kind == "ffn":
        return check_act(args, rank, tp, group, device, saturated=True)
    if kind not in ("kda", "dense"):
        raise SystemExit("--check-saturated takes --kind kda, dense or ffn")
    U = W // L
    rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
    ffn, attn, decay = saturated_weights(op.w, op.kda, tp)
    what = f"rank {rank}: {kind} at {W} rows (verify {L})"

    def launch(w, kda):
        out, held, words = _run_units(
            rt, FlashLayerOp(rt, w, 0, kda=kda), kind, W, L, tp, device, list(range(U))
        )
        # the units' writes: a verify launch's scratch (recurrent, conv), a decode
        # launch's state (conv, recurrent; slot 0 is the padding slot)
        rec = held[0][:U] if L > 1 else held[1][1 : U + 1]
        conv = held[1][:U] if L > 1 else held[0][1 : U + 1]
        finite = all(bool(torch.isfinite(t.float()).all()) for t in (*out, rec, conv))
        return out, rec, finite, words

    _, rec, finite_a, words_a = launch(op.w, attn)
    init = kda_state(U, tp, device)[0].rec_state[1 : U + 1]
    still = still_columns(rec, init, decay, what)
    out, _, finite_f, words_f = launch(ffn, op.kda)
    post = out[2][:, :, 0]
    zero = bool((post[:, SAT_POST[0]] == 0).all())
    live = bool((post[:, [i for i in range(HC_MULT) if i != SAT_POST[0]]] > 0).all())
    print(
        f"{what}: the post of the stream with the bias {SAT_POST[1]} is 0 {zero}, the "
        f"other streams' are not {live}; finite: the attention's launch {finite_a}, "
        f"the FFN's {finite_f}; error words {words_a} {words_f}",
        flush=True,
    )
    # (the launch is compiled by its first call: its code is looked at after that)
    fits = resident(rt, rank)
    rt.close()
    ok = fits and still and zero and live and finite_a and finite_f
    return ok and not any(words_a) and not any(words_f)


def check_band(args, rank, tp, group, device) -> bool:
    """Gate pre-activations next to the overflow of the f32 exp (``band_gfx942.py``):
    where 1 + exp(-x) is finite and above 2^126 (x at -88.5, -88 and -87.5), and
    beside it at -87 and -89, the launch's KDA conv SiLU, beta gate, output gate and
    both mHC post gates are SGLang's values bit for bit. A ``kda`` or ``dense`` launch
    (with ``--verify`` L a verify launch; a ``dense`` one with ``--shuffled`` on
    AITER-shuffled FP8 weights) on probe weights and a probe state, run
    twice: the first run reads the elements of the normed input that the second
    run's one-element beta and output gate rows multiply. The launch's projections,
    head outputs and attention post gate are read from its mailboxes; SGLang's
    functions get the same projections and the same committed state."""
    import band_gfx942 as band

    from sgl_amd_mono.glm53_flash.gfx942.config import KDA_DIM, KDA_HEADS, KDA_PROJ
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashLayerOp

    kind, W, L = args.kind, args.rows, max(args.verify, 1)
    if kind not in ("kda", "dense"):
        raise SystemExit("--check-band takes --kind kda or dense")
    U = W // L
    n = U * L
    P, H, KD = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
    IN = 3 * P + H + 2 * KD
    assert H > band.HEAD_GATE, "the probes take seven heads of a rank"
    rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
    what = f"rank {rank}: {kind} at {W} rows (verify {L})"

    def box(name, per_row, dtype):
        # a mailbox's value words (a slot is a word and its flag word)
        w = rt.scratch[rt.sc[name] :].view(torch.int32)[: 2 * W * per_row : 2]
        return w.contiguous().view(dtype).view(W, -1).clone()

    def launch(ffn, attn):
        ins, kw, _ = _unit_args(kind, W, L, tp, device, list(range(U)))
        state = kw["state"]
        band.band_state(state, tp)
        committed = state.conv_state.clone(), state.rec_state.clone()
        out = FlashLayerOp(rt, ffn, 0, kda=attn).launch(*ins, **kw)
        rt.advance_step()
        torch.cuda.synchronize()
        return ins, kw, committed, tuple(t.clone() for t in out), _error_words(rt)

    *_, words_a = launch(*band.band_weights(op.w, op.kda, tp))
    beta, gate = band.steering(box("proj", IN, torch.float32)[0], tp)
    if None in beta or None in gate:
        print(
            f"{what}: no one-element row puts a pre-activation at every point: beta "
            f"{beta}, output gate {gate}",
            flush=True,
        )
        rt.close()
        return False
    ffn, attn = band.band_weights(op.w, op.kda, tp, beta, gate)
    ins, kw, (conv0, rec0), out, words_b = launch(ffn, attn)
    proj, gates = box("proj", IN, torch.float32), box("gates", 2 * P, torch.float32)
    state = kw["state"]
    # the recurrent state after the first row of the first request: the verify
    # scratch's first step, or the decode launch's write to its slot
    after = state.inter_rec[0, 0] if L > 1 else state.rec_state[1]
    mix = box("mix_a", HC_MULT * (1 + HC_MULT), torch.float32)
    made = dict(
        P=P,
        state=after.float().cpu(),
        b=proj[0, 3 * P : 3 * P + H].cpu(),
        g2=gates[0, P:].cpu(),
        y=box("o_in", P // 2, torch.bfloat16)[:n].cpu(),
        post={"attention": mix[:n, :HC_MULT].cpu(), "FFN": out[2][:n, :, 0].cpu()},
        ref=band.sglang_refs(
            L=L,
            U=U,
            x=proj[:n, : 3 * P].bfloat16(),
            a=gates[:n, :P].bfloat16(),
            b=proj[:n, 3 * P : 3 * P + H].bfloat16(),
            g2=gates[:n, P:].bfloat16(),
            conv0=conv0,
            rec0=rec0,
            idx=kw["state_idx"],
            attn=attn,
            ffn=ffn,
            streams=(ins[0][:n], ins[1][:n], ins[2][:n, :, 0], ins[3][:n]),
        ),
    )
    ok = band.verdict(made, what)
    print(f"{what}: error words {words_a} {words_b}", flush=True)
    fits = resident(rt, rank)
    rt.close()
    return ok and fits and not any(words_a) and not any(words_b)


def check_kda_step(args, rank, tp, group, device) -> bool:
    """The KDA step of a ``kda`` or ``dense`` launch (with ``--verify`` L a verify
    launch; a ``dense`` one with ``--shuffled`` on AITER-shuffled FP8 weights) on
    weights, inputs and a state as drawn, against SGLang's whole KDA step (its
    conv, the recurrence of the step's form, its gated output norm:
    ``band_gfx942.sglang_refs``) on the launch's own projections and the same
    committed state, on ``DRAWS`` draws of the inputs and the state. The two steps
    round apart in the order of their sums and in the last place of an exp or a
    reciprocal square root: on each draw every row of the head outputs is held to
    a bound and the state the step writes to the spec's bounds for it
    (``band_gfx942.kda_step``), and no draw leaves an error word."""
    import band_gfx942 as band
    from msgspec.structs import replace

    from sgl_amd_mono.glm53_flash.gfx942.config import KDA_DIM, KDA_HEADS, KDA_PROJ
    from sgl_amd_mono.glm53_flash.gfx942.runner import FlashLayerOp

    kind, W, L = args.kind, args.rows, max(args.verify, 1)
    if kind not in ("kda", "dense"):
        raise SystemExit("--check-kda-step takes --kind kda or dense")
    U = W // L
    n = U * L
    P, H, KD = KDA_PROJ // tp, KDA_HEADS // tp, KDA_DIM
    rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
    # SGLang holds the output norm's weight in the model's dtype
    attn = replace(op.kda, w_on=op.kda.w_on.bfloat16().to(op.kda.w_on.dtype))
    step = FlashLayerOp(rt, op.w, 0, kda=attn)

    def box(name, per_row, dtype):
        # a mailbox's value words (a slot is a word and its flag word)
        w = rt.scratch[rt.sc[name] :].view(torch.int32)[: 2 * W * per_row : 2]
        return w.contiguous().view(dtype).view(W, -1).clone()

    ok = True
    for draw in range(DRAWS):
        what = f"rank {rank}: {kind} at {W} rows (verify {L}), draw {draw}"
        ins, kw, _ = _drawn(
            draw, lambda: _unit_args(kind, W, L, tp, device, list(range(U)))
        )
        state, idx = kw["state"], kw["state_idx"]
        conv0, rec0 = state.conv_state.clone(), state.rec_state.clone()
        step.launch(*ins, **kw)
        rt.advance_step()
        torch.cuda.synchronize()
        words = _error_words(rt)
        proj = box("proj", 3 * P + H + 2 * KD, torch.float32)
        gates = box("gates", 2 * P, torch.float32)
        if L > 1:
            # the scratch rows of the step's requests, at their places in the step
            writes = {
                "inter_rec": state.inter_rec[:U],
                "inter_conv": state.inter_conv[:U],
            }
        else:
            req = idx[:n].long()
            writes = {"state": state.rec_state[req], "conv": state.conv_state[req]}
        same = band.kda_step(
            dict(
                y=box("o_in", P // 2, torch.bfloat16)[:n].cpu(),
                writes={name: t.cpu() for name, t in writes.items()},
                ref=band.sglang_refs(
                    L=L,
                    U=U,
                    x=proj[:n, : 3 * P].bfloat16(),
                    a=gates[:n, :P].bfloat16(),
                    b=proj[:n, 3 * P : 3 * P + H].bfloat16(),
                    g2=gates[:n, P:].bfloat16(),
                    conv0=conv0,
                    rec0=rec0,
                    idx=idx,
                    attn=attn,
                ),
            ),
            what,
            kind,
        )
        print(f"{what}: error words {words}", flush=True)
        ok = ok and same and not any(words)
    fits = resident(rt, rank)
    rt.close()
    return ok and fits


def check_boundary(args, rank, tp, group, device) -> bool:
    """The mHC boundaries of an ``ffn``, ``kda`` or ``dense`` launch under torchrun
    (with ``--verify`` L a verify launch; a ``dense`` one with ``--shuffled`` on
    AITER-shuffled FP8 weights), on weights and inputs as drawn, against SGLang's
    own layer given the launch's own values at each hand-off
    (``boundary_gfx942.py``): the owed post (``hc_post``), the attention input
    (``hc_pre``) and the FFN boundary (the fused boundary SGLang's layer takes at
    up to 16 rows), on ``DRAWS`` draws of the inputs and the state. On each draw
    every row of every value handed over is held to its bound, the launch's streams
    are its own post of what was read, and SGLang's layer answered with the kernels
    a server's has (``boundary_gfx942.judge``); no draw leaves an error word."""
    import boundary_gfx942 as bd

    kind, W = args.kind, args.rows
    if kind not in ("ffn", "kda", "dense"):
        raise SystemExit("--check-boundary takes --kind ffn, kda or dense")
    kda = kind != "ffn"
    L = max(args.verify, 1) if kda else 1
    U = W // L
    n = U * L
    rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
    ok = True
    for draw in range(DRAWS):
        what = f"rank {rank}: {kind} at {W} rows (verify {L}), draw {draw}"
        ins, kw, _ = _drawn(
            draw, lambda: _unit_args(kind, W, L, tp, device, list(range(U)))
        )
        # the peer-buffer slot the launch takes: its step counter and layer (the
        # kernel's ``read_epoch``)
        slot = (int(rt.epoch[0]) * rt.key.launches_per_step + op.layer) & 1
        out = op.launch(*ins, **kw)
        rt.advance_step()
        torch.cuda.synchronize()
        words = _error_words(rt)
        vals = {
            name: (t[:, :n] if name == "parts" else t[:n])
            for name, t in bd.launch_values(rt, W, slot, kda).items()
        }
        vals["post"], vals["comb"] = out[2][:n, :, 0].clone(), out[3][:n].clone()
        x_attn = bd.reduce_parts(vals["parts"])
        rows = (ins[0][:n], ins[1][:n], ins[2][:n, :, 0], ins[3][:n])
        ref = bd.sglang_boundaries(rows, vals, x_attn, op.w, op.kda if kda else None)
        same = bd.judge(rows, vals, x_attn, ref, what)
        print(f"{what}: error words {words}", flush=True)
        ok = ok and same and not any(words)
    fits = resident(rt, rank)
    rt.close()
    return ok and fits


def major_route_plans(rows: int, tp: int) -> dict:
    """The routings ``--check-major`` steers a launch to: name -> [rows, 8] global
    expert ids, a row's best first (its slot order), with E = 288 / tp experts a rank.

    - ``steered``: ``ep_route_plan`` (rows whose 8 experts are all one rank's, rows
      spread over the ranks, every rank's first and last expert, two rows on the same
      experts in opposite slot orders, random rows);
    - ``same``: every row the same 8 experts, spread over the ranks, each row in
      another slot order: one read of an expert serves every row, and a row's slot
      order is not its experts' order;
    - ``one_rank``: every row the same 8 experts of the last rank: that rank runs every
      (row, slot) on 8 experts, every other rank none;
    - ``pairs``: rows 2 i and 2 i + 1 on the same 8 experts in opposite slot orders,
      each pair on its own experts;
    - ``pool``: every row 8 of the same 12 experts (spread over the ranks) in a random
      order: experts most rows pick, in every slot;
    - ``disjoint``: no expert in two rows; row 0's all of rank 0, row 1's all of the
      last rank, the other rows' spread over the ranks;
    - ``random``: 8 random experts a row (few experts in two rows)."""
    E = N_EXPERTS // tp
    step = -(-8 // tp)
    g = torch.Generator().manual_seed(47)

    def turned(ids, s):
        """``ids`` in row s's slot order: rotated by s, every other row reversed (no
        two of 16 rows in the same order)."""
        k = s % len(ids)
        out = ids[k:] + ids[:k]
        return out[::-1] if (s + s // len(ids)) % 2 else out

    same = [(j % tp) * E + 5 + 9 * (j // tp) for j in range(8)]
    one = [(tp - 1) * E + 3 + 4 * j for j in range(8)]
    pool = [(j % tp) * E + 1 + 2 * (j // tp) for j in range(12)]

    def pair(i):
        return [(j % tp) * E + 18 + step * i + j // tp for j in range(8)]

    def apart(s):
        if s == 0:
            return list(range(8))
        if s == 1:
            return [(tp - 1) * E + 8 + j for j in range(8)]
        return [(j % tp) * E + 16 + (s - 2) * step + j // tp for j in range(8)]

    plans = {
        "steered": ep_route_plan(rows, tp).tolist(),
        "same": [turned(same, s) for s in range(rows)],
        "one_rank": [turned(one, s) for s in range(rows)],
        "pairs": [pair(s // 2)[:: -1 if s % 2 else 1] for s in range(rows)],
        "pool": [
            [pool[i] for i in torch.randperm(12, generator=g)[:8].tolist()]
            for _ in range(rows)
        ],
        "disjoint": [apart(s) for s in range(rows)],
        "random": [
            torch.randperm(N_EXPERTS, generator=g)[:8].tolist() for _ in range(rows)
        ],
    }
    for name, plan in plans.items():
        for ids in plan:
            assert len(set(ids)) == 8 and 0 <= min(ids) and max(ids) < N_EXPERTS, (
                name,
                ids,
            )
    return {name: torch.tensor(plan) for name, plan in plans.items()}


def _moe_scratch(rt, rows: int) -> dict:
    """What a MoE launch left in its scratch, as a check compares it: the routing
    (``sel``: slot 0 the shared expert, then the 8 picks; ``prob``: their route
    weights' bits), each row's slots on this rank (``local``), and of every
    (row, slot) this rank ran (its routed slots, and the shared expert's slice of
    every row) the mid (bf16 pairs; the shared expert's f32 words, ``mid_sh``), the
    quantized mid (FP8 words) and its block scales' bits (``slots``)."""
    from sgl_amd_mono.glm53_flash.gfx942.config import MOE_SLOTS, TOP_K

    R = rt.key.inter
    SH = rt.key.shared_inter or R
    E = rt.key.experts
    row = TOP_K * R + SH
    first = rt.rank * E % N_EXPERTS

    def words(name, per_row):
        w = rt.scratch[rt.sc[name] :].view(torch.int32)[: 2 * rows * per_row : 2]
        return w.contiguous().cpu().view(rows, per_row)

    sel, prob = words("sel", MOE_SLOTS), words("prob", MOE_SLOTS)
    local = words("local", MOE_SLOTS)
    mid, midq = words("mid", row // 2), words("midq", row // 4)
    midqs = words("midqs", row // ACT_BLOCK)
    mid_sh = words("mid_sh", SH)
    slots = {}
    for s in range(rows):
        for k in range(MOE_SLOTS):
            e = int(sel[s, k])
            if k == 0:
                lo, n = TOP_K * R, SH
            elif first <= e < first + E:
                lo, n = (k - 1) * R, R
            else:
                continue
            slots[(s, k)] = (
                (mid_sh[s] if k == 0 else mid[s, lo // 2 : (lo + n) // 2]).clone(),
                midq[s, lo // 4 : (lo + n) // 4].clone(),
                midqs[s, lo // ACT_BLOCK : (lo + n) // ACT_BLOCK].clone(),
            )
    held = [local[s, 1 : 1 + int(local[s, 0])].tolist() for s in range(rows)]
    return dict(sel=sel, prob=prob, local=held, slots=slots)


def check_major(args, rank, tp, group, device) -> bool:
    """The expert-major MoE stages against the row-major ones: a launch of ``ffn`` or
    ``kda`` (with ``--verify`` L: a verify launch) at ``--rows`` is built both ways
    and run on the same weights, inputs and state, first as drawn (for the launch's
    FFN input), then on a router built for that input for each routing of
    ``major_route_plans``. On every routing: the routing is the plan's; the outputs
    (x, residual, post, comb) and the state the launch wrote are the same bytes; and
    so are, of every (row, slot) the rank ran, the mid its up/gate tasks published,
    its quantized mid and block scales, and the routing words. An expert's weights
    read once for all of its rows give each row what its own read gave it."""
    global MAJOR
    import msgspec

    from sgl_amd_mono.glm53_flash.gfx942.packing import pack_bf16

    kind, W, L = args.kind, args.rows, max(args.verify, 1)
    if kind not in ("ffn", "kda"):
        raise SystemExit("--check-major takes --kind ffn or kda")
    if kind == "ffn":
        L = 1
    order = list(range(W // L))
    saved = MAJOR
    try:
        tag = f"rank {rank}"
        plans = major_route_plans(W, tp if EP else 4)
        runs = []
        for major in (False, True):
            MAJOR = major
            rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
            w0 = op.w
            # as drawn first: the launch's FFN input, which the routers are built for
            _, _, words = _run_units(rt, op, kind, W, L, tp, device, order)
            a = ffn_input(rt, W).float()
            got = {"a": a.cpu(), "fits": resident(rt, rank), "words": words}
            for name, plan in plans.items():
                router = steer_router(a, plan)
                op.w = msgspec.structs.replace(w0, w_r=pack_bf16(router))
                out, held, words = _run_units(rt, op, kind, W, L, tp, device, order)
                got[name] = dict(
                    out=[t.cpu() for t in out],
                    held=[t.clone().cpu() for t in held],
                    words=words,
                    **_moe_scratch(rt, W),
                )
            runs.append(got)
            rt.close()
            del rt, op, w0
            gc.collect()
            torch.cuda.empty_cache()
        rows_run, major_run = runs
        good = rows_run["fits"] and major_run["fits"]
        good = good and torch.equal(rows_run["a"], major_run["a"])
        good = good and not any(rows_run["words"]) and not any(major_run["words"])
        E = N_EXPERTS // tp if EP else N_EXPERTS
        first = rank * E % N_EXPERTS
        for name, plan in plans.items():
            a_, b_ = rows_run[name], major_run[name]
            sel = a_["sel"][:, 1:]
            steered = torch.equal(sel.sort(-1).values, plan.sort(-1).values.int())
            in_order = torch.equal(sel, plan.int())
            mine = (sel >= first) & (sel < first + E)
            picked = sel[mine].tolist()
            units = len(set(picked))
            most = max((picked.count(e) for e in set(picked)), default=0)
            outs = [_same_bytes(x, y) for x, y in zip(a_["out"], b_["out"])]
            writes = [_same_bytes(x, y) for x, y in zip(a_["held"], b_["held"])]
            routing = (
                torch.equal(a_["sel"], b_["sel"])
                and torch.equal(a_["prob"], b_["prob"])
                and a_["local"] == b_["local"]
            )
            same_slots = set(a_["slots"]) == set(b_["slots"])
            differ = [
                key
                for key in sorted(set(a_["slots"]) & set(b_["slots"]))
                if not all(
                    torch.equal(x, y)
                    for x, y in zip(a_["slots"][key], b_["slots"][key])
                )
            ]
            finite = bool(torch.isfinite(a_["out"][0].float()).all())
            clean = not any(a_["words"]) and not any(b_["words"])
            this = (
                steered
                and all(outs)
                and all(writes)
                and routing
                and same_slots
                and not differ
                and finite
                and clean
                and len(a_["slots"]) == len(picked) + W
            )
            good = good and this
            print(
                f"{tag}: {kind} at {W} rows, routing '{name}': as planned {steered} "
                f"(slot order too {in_order}); the rank holds {len(picked)} "
                f"(row, slot)s on {units} experts, the most rows on one {most}; "
                f"row-major vs expert-major: outputs the same bytes {outs}, writes "
                f"{writes}, routing words {routing}, the mid, quantized mid and "
                f"scales of {len(a_['slots'])} (row, slot)s differ in "
                f"{len(differ)}{' ' + str(differ[:6]) if differ else ''}; finite "
                f"{finite}; error words {a_['words']} {b_['words']} "
                f"-> {'ok' if this else 'FAILED'}",
                flush=True,
            )
        print(
            f"{tag}: expert-major equals row-major on every routing {good}", flush=True
        )
    finally:
        MAJOR = saved
    return good


def check_entry(args, rank, tp, group, device) -> bool:
    """The entry a step uses after a layer that ran outside the launches (SGLang's own
    sparse-attention layer in the mixed step): a launch given ``x = 0, post = 1,
    comb = I`` takes the streams it is handed as its seam's streams, bit for bit.

    The streams are finite bf16 values of both signs over a wide exponent range, with
    +0.0 planted in every stream of every row; row 0 spans the whole range and holds
    the largest finite bf16 and the smallest normal in every stream (what follows the
    seam overflows on such a row, so the other rows keep to exponents whose squares
    sum, and must come out finite: the comparison is then not one of NaN with NaN).
    The entry is run against launches whose seam yields the same streams from other
    inputs, by sums that are exact whatever their order: ``post = 0`` and a
    permutation matrix as comb (stream j = R[p(j)], which also fixes that comb[i][j]
    weighs input stream i into stream j), and ``post = 1, comb = 0`` (every stream =
    x). The outputs are the same bytes; the transposed permutation's are not. A -0.0
    handed in gives the bytes +0.0 gives (the seam's sum starts from +0.0). The MoE
    launch alone (``ffn``) returns its seam's streams as its ``residual`` output:
    there the streams handed in come back bit for bit, a -0.0 as +0.0.

    With ``--verify`` L (``kda``, ``dense``): the same of the verify launch, which is
    what a server's step runs after such a layer. The row of the edge values is then
    the last row of the last request: a request's rows share its recurrent state,
    and what overflows in one row reaches the rows after it."""
    kind, W = args.kind, args.rows
    if kind not in ("ffn", "kda", "dense"):
        raise SystemExit("--check-entry takes --kind ffn, kda or dense")
    L = max(args.verify, 1) if kind != "ffn" else 1
    if W % L:
        raise SystemExit("--check-entry --verify L takes whole requests of L rows")
    rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device)
    order = list(range(W // L))
    # the row that spans the whole exponent range, and the rows that must stay finite
    edge = W - 1 if L > 1 else 0
    rest = [r for r in range(W) if r != edge]
    p = [1, 2, 3, 0]
    assert HC_MULT == len(p)
    eye = torch.eye(HC_MULT, device=device)
    big = torch.finfo(torch.bfloat16).max
    tiny = torch.finfo(torch.bfloat16).tiny

    def planted(res, zero=0.0):
        """``res`` with every value's exponent redrawn (the edge row: over the whole
        range; the other rows: +-40), no subnormal; the edge row's streams start with
        the edge values; every stream holds +0.0 in column 4 and ``zero`` in column
        5."""
        g = _gen(23, device)
        e = torch.randint(-40, 41, res.shape, generator=g, device=device)
        e[edge] = torch.randint(-100, 101, res.shape[1:], generator=g, device=device)
        r = (res.float() * torch.exp2(e.float())).clamp(-big, big)
        low = (r != 0) & (r.abs() < tiny)
        r = torch.where(low, torch.copysign(torch.full_like(r, tiny), r), r)
        for c, v in enumerate((big, -big, tiny, -tiny)):
            r[edge, :, c] = v
        r[:, :, 4] = 0.0
        r[:, :, 5] = zero
        return r.bfloat16()

    handed = {}

    def entry(name, streams):
        def f(x, res, post, comb):
            handed[name] = streams(x, res).contiguous()
            return (
                torch.zeros_like(x),
                handed[name],
                torch.ones_like(post),
                eye.expand_as(comb).contiguous(),
            )

        return f

    def permuting(transposed):
        def f(x, res, post, comb):
            c = torch.zeros_like(comb)
            for j in range(HC_MULT):
                if transposed:
                    c[:, j, p[j]] = 1.0
                else:
                    c[:, p[j], j] = 1.0
            return x, planted(res), torch.zeros_like(post), c

        return f

    def post_only(x, res, post, comb):
        return x, res, torch.ones_like(post), torch.zeros_like(comb)

    runs, ok = {}, True
    for name, shape in (
        ("entry", entry("entry", lambda x, res: planted(res)[:, p])),
        ("permuting", permuting(False)),
        ("transposed", permuting(True)),
        ("entry -0", entry("entry -0", lambda x, res: planted(res, -0.0)[:, p])),
        ("post only", post_only),
        (
            "entry x",
            entry("entry x", lambda x, res: x[:, None, :].expand(-1, HC_MULT, -1)),
        ),
    ):
        out, _, words = _run_units(rt, op, kind, W, L, tp, device, order, shape=shape)
        ok = ok and not any(words)
        runs[name] = out
    ok = ok and resident(rt, rank)

    def same(a, b):
        return all(_same_bytes(u, v) for u, v in zip(runs[a], runs[b]))

    as_perm = same("entry", "permuting")
    # the rows other than the edge row tell the two permutations apart, on finite
    # outputs
    control = not all(
        _same_bytes(u[rest], v[rest]) for u, v in zip(runs["entry"], runs["transposed"])
    )
    neg_zero = same("entry", "entry -0")
    as_post = same("entry x", "post only")
    finite = all(
        bool(torch.isfinite(t.float()).all())
        for name in ("entry x", "post only")
        for t in runs[name]
    ) and all(bool(torch.isfinite(t[rest].float()).all()) for t in runs["entry"])
    print(
        f"rank {rank}: {kind} at {W} rows (verify {L}): the entry (x 0, post 1, comb "
        f"I) on streams R[p(j)] over the exponent range (row {edge}: the largest, the "
        f"smallest normal; +0.0 in every stream) equals the launch of post 0 and a "
        f"permuting comb {as_perm} (the transposed permutation differs {control}); a "
        f"-0.0 handed in gives the bytes of +0.0 {neg_zero}; on streams x equals the "
        f"launch of post 1 and comb 0 {as_post}; the other rows finite {finite}",
        flush=True,
    )
    ok = ok and as_perm and control and neg_zero and as_post and finite
    if kind == "ffn":
        # this launch's residual output is its seam's streams
        back = runs["entry"][1].reshape(W, HC_MULT, -1)
        direct = _same_bytes(back, handed["entry"][:W].reshape(W, HC_MULT, -1))
        zero = runs["entry -0"][1].reshape(W, HC_MULT, -1)[:, :, 5]
        was_neg = bool((handed["entry -0"][:W, :, 5].view(torch.int16) == -32768).all())
        plus = was_neg and bool((zero.contiguous().view(torch.int16) == 0).all())
        print(
            f"rank {rank}: the launch's residual output is the streams handed in, bit "
            f"for bit {direct}; where -0.0 was handed in it holds +0.0 {plus}",
            flush=True,
        )
        ok = ok and direct and plus
    rt.close()
    return ok


def _digest(t: torch.Tensor) -> str:
    import hashlib

    raw = t.detach().contiguous().cpu().reshape(-1).view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def check_digest(args, rank, tp, group, device) -> bool:
    """Recorded outputs: the SHA-256 of a launch's outputs and of the state it wrote,
    on the fixed inputs and weights of ``--check-rows`` (``ffn``, ``kda``, ``dense`` or
    ``head`` at ``--rows``; with ``--verify`` L a verify launch). ``--digest FILE``
    keeps one table, ``FILE.json``: a launch's outputs (the same on every rank) and
    each rank's writes (a rank holds its own heads' state). A launch in it must
    give the same digests. A launch not in it fails the check: only with
    ``--record-digest`` is it recorded (a table is written on purpose, never by a
    run that meant to compare and found nothing to compare with). A later version of the launch
    that keeps the arithmetic reproduces every digest; a change of any sum's order
    or rounding does not. With ``--pad-rows`` the trailing requests they reach into
    are pad requests (an entry of its own in the table).

    The table's launches are built without the stop and its dense ones on row-major
    FP8. ``--stop`` builds the launch with the stop, as a server's is (a failed wait
    then faults in place of setting an error word), and ``--shuffled`` (``dense``)
    takes AITER-shuffled FP8, the layout a server's dense launches read: neither is
    another entry, the launch must give the digests recorded under its name."""
    import json

    kind, W, L = args.kind, args.rows, max(args.verify, 1)
    if kind not in ("ffn", "kda", "dense", "head"):
        raise SystemExit("--digest takes --kind ffn, kda, dense or head")
    if kind in ("ffn", "head"):
        L = 1
    rt, op = _unit_runtime(args, kind, W, L, rank, tp, group, device, stop=args.stop)
    units = W // L - (args.pad_rows + L - 1) // L
    out, held, words = _run_units(rt, op, kind, W, L, tp, device, list(range(units)))
    ok = resident(rt, rank) and not any(words)
    # the launch was built with a head shared out (its scratch has their mailbox)
    split = "kda_o" in rt.sc
    rt.close()
    name = f"{kind}, {W} rows, verify {L}, tp {tp}"
    if kind in ("ffn", "kda"):
        # how the launch holds its experts (a dense launch and the tail have none)
        name += f", experts {'expert parallel' if EP else 'expert-parallel stages'}"
    if args.pad_rows:
        name += f", {args.pad_rows} pad rows"
    got = {"outputs": [_digest(t) for t in out], "writes": [_digest(t) for t in held]}
    path = f"{args.digest}.json"
    table = json.load(open(path)) if os.path.exists(path) else {}
    if name in table:
        want = table[name]
        same = (
            want["outputs"] == got["outputs"] and want["writes"][rank] == got["writes"]
        )
        parts = f" (a head over {args.kda_parts} CTAs)" if split else ""
        print(
            f"rank {rank}: {name}{parts}: digests equal the recorded ones {same}",
            flush=True,
        )
        if not same:
            print(
                f"rank {rank}: recorded {want['outputs']} {want['writes'][rank]}, "
                f"got {got}",
                flush=True,
            )
        return ok and same
    if not args.record_digest:
        print(
            f"rank {rank}: {name}: not in {path} (nothing to compare with; "
            f"--record-digest records it)",
            flush=True,
        )
        return False
    # not in the table, and asked to record: every rank's digests go to rank 0
    every = [None] * tp
    dist.all_gather_object(every, got, group=group)
    agree = all(g["outputs"] == every[0]["outputs"] for g in every)
    if rank == 0 and agree:
        table[name] = {
            "outputs": every[0]["outputs"],
            "writes": [g["writes"] for g in every],
        }
        with open(path, "w") as f:
            json.dump(table, f, indent=1, sort_keys=True)
            f.write("\n")
    print(
        f"rank {rank}: {name}: recorded {got['outputs'][0][:16]}.. (the ranks' "
        f"outputs agree {agree})",
        flush=True,
    )
    return ok and agree


def _changed_rows(before: torch.Tensor, after: torch.Tensor) -> set:
    d = (before != after).reshape(before.shape[0], -1).any(1)
    return set(d.nonzero().flatten().tolist())


def writes_only_its_rows(extra: dict, before: dict) -> bool:
    """After one launch: the state rows that changed are exactly the valid rows' (pad
    rows write nothing)."""
    from msgspec.structs import asdict

    idx = extra["state_idx"].tolist()
    want = {
        "conv_state": {i for i in idx if i > 0},
        "rec_state": {i for i in idx if i > 0},
    }
    now = asdict(extra["state"])
    ok = True
    for name, rows_want in want.items():
        got = _changed_rows(before[name], now[name])
        if got != rows_want:
            print(
                f"{name}: changed rows {sorted(got)}, the valid rows' {sorted(rows_want)}"
            )
            ok = False
    return ok


# The checks, each by the option that asks for it, in the order ``run_check`` looks
# for them. A run takes one. ``--verify`` is the last: alone it is a check, and with
# another check it says which launch that check builds
CHECKS = (
    ("timeline", check_timeline),
    ("check_major", check_major),
    ("digest", check_digest),
    ("fail_stop", check_fail_stop),
    ("check_twice", check_twice),
    ("check_rows", check_rows),
    ("check_widths", check_widths),
    ("check_entry", check_entry),
    ("check_saturated", check_saturated),
    ("check_band", check_band),
    ("check_kda_step", check_kda_step),
    ("check_boundary", check_boundary),
    ("compare_shuffled", compare_shuffled),
    ("check_routing", check_routing),
    ("check_dense", check_dense),
    ("check_act", check_act),
    ("check_moe", check_moe),
    ("check_fused_moe", check_fused_moe),
    ("check_embed", check_embed),
    ("check_head", check_head),
    ("check_state_bf16", check_state_bf16),
    ("chain", check_chain),
    ("replays", check_replays),
    ("verify", check_verify),
)


def main() -> int:
    """One check, or several in one process: their argument lists separated by
    ``--next`` run one after the other on the same ranks (each prints its verdict;
    the exit code is 0 when all passed)."""
    runs, cur = [], []
    for a in sys.argv[1:]:
        if a == "--next":
            runs.append(cur)
            cur = []
        else:
            cur.append(a)
    runs.append(cur)
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("gloo")
    group = dist.new_group(backend="gloo")
    failed = 0
    for argv in runs:
        rc = run_check(argv, rank, tp, group, device)
        failed += rc != 0
        if len(runs) > 1:
            verdict = "ok" if rc == 0 else "FAILED"
            print(f"rank {rank}: [{' '.join(argv)}] {verdict}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    return 1 if failed else 0


def run_check(argv, rank, tp, group, device) -> int:
    global EP, EP_LOCAL, MAJOR, ACT_GAIN
    from sgl_amd_mono.common import guard

    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=KINDS, default="ffn")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--deadline", type=float, default=60.0)
    ap.add_argument("--launches", type=int, default=3)
    ap.add_argument("--compare-shuffled", action="store_true")
    ap.add_argument("--check-routing", action="store_true")
    ap.add_argument("--check-dense", action="store_true")
    ap.add_argument("--check-moe", action="store_true")
    ap.add_argument(
        "--check-fused-moe",
        action="store_true",
        help="a row's routed experts, summed, against SGLang's AITER runner on the "
        "launch's FFN input rows, slots and route weights",
    )
    ap.add_argument(
        "--check-act",
        action="store_true",
        help="the MoE launch's FP8 activations against AITER's per_1x128 on its own rows",
    )
    ap.add_argument("--check-embed", action="store_true")
    ap.add_argument("--check-head", action="store_true")
    ap.add_argument("--replays", type=int, default=0, help="graph replays of a step")
    ap.add_argument(
        "--chain",
        type=int,
        default=0,
        help="verify steps (--verify L) against one decode launch a token, each "
        "request committing a random 1 .. L accepted rows after a step, bitwise",
    )
    ap.add_argument("--layers", type=int, default=1, help="launches a step (--replays)")
    ap.add_argument("--pad-rows", type=int, default=0, help="trailing pad rows")
    ap.add_argument("--step-rows", type=int, default=0, help="an embed step's rows")
    ap.add_argument(
        "--verify", type=int, default=0, help="an MTP verify launch's rows a request"
    )
    ap.add_argument(
        "--kda-parts",
        type=int,
        default=KDA_PARTS,
        choices=(1, 2, 4),
        help="--verify L: a (request, head)'s state update shared out over this many "
        "CTAs (FlashBuild.kda_parts; default: as the server builds it, 1: unsplit); "
        "the launch's bytes are those of 1",
    )
    ap.add_argument(
        "--writes", action="store_true", help="check the rows a launch writes"
    )
    ap.add_argument(
        "--check-state-bf16",
        action="store_true",
        help="a kda, dense or embed launch on a bf16 state vs on f32 (with --verify: "
        "a verify launch)",
    )
    ap.add_argument("--check-twice", action="store_true")
    ap.add_argument(
        "--fail-stop",
        action="store_true",
        help="the fail-stop test's worker (one process a rank, not torchrun): a "
        "kda or dense verify launch that stops on a failed wait, --launches steps, "
        "a line a completed step; SGLANG_AMD_MONO_FAULT_INJECT stalls a rank",
    )
    ap.add_argument("--check-rows", action="store_true")
    ap.add_argument("--check-widths", type=str, default="", help="two widths, A,B")
    ap.add_argument("--check-entry", action="store_true")
    ap.add_argument(
        "--check-saturated",
        action="store_true",
        help="a kda or dense launch (with --verify: a verify launch), or an ffn "
        "launch's shared expert, on gate pre-activations past the overflow of the "
        "f32 exp",
    )
    ap.add_argument(
        "--check-band",
        action="store_true",
        help="a kda or dense launch (with --verify: a verify launch) on gate "
        "pre-activations next to the overflow of the f32 exp, against SGLang's "
        "own functions",
    )
    ap.add_argument(
        "--shuffled",
        action="store_true",
        help="--check-band, --check-kda-step, --check-boundary and --digest on a "
        "dense launch, --check-embed and --replays with --verify: the dense FP8 "
        "weights in AITER's (16, 16) layout, which a server's dense launches read "
        "(FlashBuild.dense_shuffled)",
    )
    ap.add_argument(
        "--check-kda-step",
        action="store_true",
        help="the KDA step of a kda or dense launch (with --verify: a verify launch) "
        "on values as drawn against SGLang's whole KDA step on the same inputs: "
        "every row of the head outputs within a bound, the written state within the "
        "spec's bounds",
    )
    ap.add_argument(
        "--check-boundary",
        action="store_true",
        help="the mHC boundaries of an ffn, kda or dense launch (with --verify: a "
        "verify launch) on values as drawn against SGLang's own layer on the "
        "launch's values: every row of every value handed over within its bound",
    )
    ap.add_argument(
        "--digest",
        type=str,
        default="",
        help="compare the launch's output digests with the ones recorded in "
        "FILE.json (a launch that is not there fails)",
    )
    ap.add_argument(
        "--record-digest",
        action="store_true",
        help="with --digest: record a launch that is not in the table yet",
    )
    ap.add_argument(
        "--stop",
        action="store_true",
        help="with --digest: the launch built with the stop, as a server's is",
    )
    ap.add_argument(
        "--ep",
        action="store_true",
        help="expert parallel: 288 / tp whole routed experts a rank and its slice of "
        "the shared expert (SGLang at --ep-size = --tp-size)",
    )
    ap.add_argument(
        "--act-gain",
        type=float,
        default=1.0,
        help="the MoE's FFN norm weight times this: at 4 the experts' gate and up "
        "sums pass the SwiGLU limit (--check-act, --check-moe)",
    )
    ap.add_argument(
        "--ep-local",
        action="store_true",
        help="the expert-parallel MoE stages on experts sliced by TP",
    )
    ap.add_argument(
        "--expert-major",
        action="store_true",
        help="the MoE launches take the expert-major stages (an expert's weights "
        "read once for every row that picks it)",
    )
    ap.add_argument(
        "--check-major",
        action="store_true",
        help="the expert-major launch against the row-major one on steered routings",
    )
    ap.add_argument(
        "--timeline",
        type=int,
        default=0,
        help="graph replays of a step of --layers launches built with the stage marks",
    )
    ap.add_argument(
        "--timeline-off",
        action="store_true",
        help="with --timeline: the same step without the marks (its time alone)",
    )
    ap.add_argument(
        "--timeline-out",
        type=str,
        default="",
        help="with --timeline: save the marks to PREFIX.rank<r>.pt",
    )
    ap.add_argument("--warm", type=int, default=10, help="--timeline: replays before")
    ap.add_argument(
        "--shared-weights",
        action="store_true",
        help="--timeline: every layer of the step on one set of weights",
    )
    ap.add_argument(
        "--no-stop",
        action="store_true",
        help="--timeline: a failed wait keeps the launch running (the other checks' form)",
    )
    ap.add_argument(
        "--twin",
        action="store_true",
        help="--timeline --verify L: every request of the step is the first one "
        "(rows and state): the experts of the one-request step at any width",
    )
    ap.add_argument(
        "--pool",
        type=int,
        default=0,
        help="--timeline on a MoE launch: the routing keeps to this many experts",
    )
    args = ap.parse_args(argv)
    if not args.timeline and (
        args.timeline_off
        or args.timeline_out
        or args.shared_weights
        or args.no_stop
        or args.twin
        or args.pool
    ):
        raise SystemExit(
            "--timeline-off, --timeline-out, --shared-weights, --no-stop, --twin and "
            "--pool go with --timeline N"
        )
    if not args.digest and (args.record_digest or args.stop):
        raise SystemExit("--record-digest and --stop go with --digest FILE")
    EP, EP_LOCAL, MAJOR = args.ep, args.ep_local, args.expert_major
    assert not (EP and EP_LOCAL)
    assert not MAJOR or EP or EP_LOCAL, "--expert-major takes --ep (or --ep-local)"
    ACT_GAIN = args.act_gain
    if tp == 1:
        raise SystemExit("one process cannot run a check: the launches take 4 ranks")
    # one check a run: a second one would not run, and would not say so
    asked = [n for n, _ in CHECKS if n != "verify" and getattr(args, n)]
    if len(asked) > 1:
        raise SystemExit(
            "one check a run (several runs: --next), and these were asked for: "
            + ", ".join("--" + n.replace("_", "-") for n in asked)
        )
    # --shuffled is taken by six checks, and only as the check that runs: with any
    # other, or with none, it is refused
    shuffled_with = (
        "--shuffled goes with --check-band, --check-kda-step, --check-boundary and "
        "--digest on --kind dense, with --check-embed --verify L and with --replays "
        "--verify L on --kind dense or embed"
    )
    on_dense = (check_band, check_kda_step, check_boundary, check_digest)
    for name, check in CHECKS:
        if getattr(args, name):
            if args.shuffled and not (
                (check in on_dense and args.kind == "dense")
                or (check is check_embed and args.verify > 1)
                or (
                    check is check_replays
                    and args.verify > 1
                    and args.kind in ("dense", "embed")
                )
            ):
                raise SystemExit(shuffled_with)
            return 0 if check(args, rank, tp, group, device) else 1
    if args.shuffled:
        raise SystemExit(shuffled_with)
    # the state a launch writes is its KDA layer's: the MoE alone and the tail have
    # none, and no pad rows that this check would see
    if (args.writes or args.pad_rows) and args.kind not in ("kda", "dense", "embed"):
        raise SystemExit(
            "--writes and --pad-rows take a launch with a KDA state here: --kind "
            "kda, dense or embed"
        )
    rt, launches, _, ins = build(args, args.kind, rank, tp, group, device)
    op, extra = launches[0]
    outs, written = [], True
    for n in range(args.launches):
        if args.writes and n == 0:
            from msgspec.structs import asdict

            held = asdict(extra["state"])
            before = {k: t.clone() for k, t in held.items() if t is not None}
        out = run_step(args.kind, launches, ins)
        rt.advance_step()
        torch.cuda.synchronize()
        words = rt.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1].tolist()
        outs.append(tuple(t.clone() for t in out))
        print(f"rank {rank} launch {n}: error words {words}", flush=True)
        if any(words):
            return 1
        if args.writes and n == 0:
            written = writes_only_its_rows(extra, before)
            print(f"rank {rank}: writes only its rows {written}", flush=True)
    xs = [torch.zeros_like(outs[-1][0]) for _ in range(tp)]
    dist.all_gather_object(xs, outs[-1][0].cpu())
    same = all(torch.equal(xs[0], t) for t in xs)
    finite = bool(torch.isfinite(outs[-1][0].float()).all())
    fits = resident(rt, rank)
    print(f"rank {rank}: ranks agree {same}, finite {finite}", flush=True)
    rt.close()
    return 0 if same and finite and written and fits else 1


if __name__ == "__main__":
    sys.exit(main())
