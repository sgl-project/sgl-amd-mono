# SPDX-License-Identifier: Apache-2.0
"""aiter's routed experts (GLM-5.3-Flash block FP8 at a TP4 rank: hidden 4096,
intermediate 512, 289 experts, 9 slots, 128 x 128 block scales, SiLU clamp 10) on the
wide launch's routing, from the launch's sort (``glm53_flash.presort.injected``)
against aiter's own, at 4 steps a size (the bucket, two smaller steps, the bucket):

    moe_sort     a step's rows : the block size aiter sorted at : whose sort ran
                 (``launch`` or ``aiter``). aiter sorts on the host at BM = 16 up to
                 32 rows, and at the rows SGLang's tuned table gives it beyond
    moe_row      the largest row error (relative, a token's 4096 outputs) of the
                 steps on the launch's sort against aiter's own sort
    moe_row_ctl  the same between runs of aiter's own sort (its down GEMM
                 accumulates with bf16 atomics): the bound is ROW_BOUND x this
    moe_neg      the negative control, a step on the launch's sort with one valid
                 (token, expert) row turned to pad: its row error, which must
                 break the bound
    moe_bad      steps that break a rule: the launch's sort not taken at
                 ``sort_rows`` rows or fewer, or taken past them; a BM = 16 host
                 sort that did not take it; moe_row past the bound; a negative
                 control within it
    moe_pad      nonzero elements in the output rows past a step's tokens

and with ``--time`` the experts' launches of 4 layers replayed in a HIP graph, us a
layer, aiter's sort -> the launch's. aiter picks its kernels as on a server: from
SGLang's in-tree tuned rows where it has them (``install_aiter_tuned_tables``)."""

import time

import aiter
import aiter.fused_moe as fm
import torch
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import shuffle_weight
from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch
from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

from sgl_amd_mono.glm53_flash import presort
from sgl_amd_mono.glm53_flash.gfx950.config import HIDDEN
from sgl_amd_mono.glm53_flash.gfx950.wide import sort as wsort

INTER, LIMIT, BLOCK = 512, 10.0, 128
_W = {}


def weights(dev, layers):
    """``layers`` sets of random block-FP8 experts in aiter's shuffled layout:
    (gate | up, its scales), (down, its scales)."""
    have = _W.setdefault(dev, [])
    g = torch.Generator(device=dev).manual_seed(31 + len(have))
    while len(have) < layers:
        q = []
        for n, k in ((2 * INTER, HIDDEN), (HIDDEN, INTER)):
            t = torch.randn(
                wsort.E, n // BLOCK, BLOCK, k // BLOCK, BLOCK, device=dev, generator=g
            )
            s = t.abs().amax(dim=(2, 4), keepdim=True) / 448.0
            w = shuffle_weight(
                (t / s).to(torch.float8_e4m3fn).view(wsort.E, n, k), layout=(16, 16)
            ).contiguous()
            w.is_shuffled = True
            q.append((w, s.view(wsort.E, n // BLOCK, k // BLOCK).contiguous()))
            del t
        have.append(q)
    return have


def experts(W, x, ids, wts, output=None):
    (w13, s13), (w2, s2) = W
    kw = {} if output is None else {"output": output}
    return fm.fused_moe(
        x,
        w13,
        w2,
        wts,
        ids,
        quant_type=aiter.QuantType.per_1x128,
        activation=aiter.ActivationType.Silu,
        w1_scale=s13,
        w2_scale=s2,
        swiglu_limit=LIMIT,
        gate_mode=GateMode.SEPARATED.value,
        **kw,
    )


# the launch's sort changes no arithmetic: a step on it differs from aiter's own
# sort as two runs of aiter's own do
ROW_BOUND = 2.0


def row_rel(a, b):
    """The largest relative error of a row (a token's outputs)."""
    a, b = a.float(), b.float()
    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-30)).max().item()


def graph_us(fn, calls, reps=200):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        keep = fn()  # noqa: F841
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(reps):
            g.replay()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / reps / calls * 1e6)
    return best


def drop_one(views, b):
    """The launch's sort with its first valid row turned to pad (id ``b``, weight
    0): one (token, expert) pair dropped."""
    v = {k: t.clone() for k, t in views.items()}
    row = int((v["sorted_token_ids"] != b).nonzero()[0])
    v["sorted_token_ids"][row] = b
    v["sorted_weights"][row] = 0.0
    v["m_indices"][row] = b
    return v


def check(go, x, ids, wts, sbuf, sly, moe_out, m, tt, timeit, sort_rows):
    # as a server starts: SGLang's tuned rows, then its sort wrapper, the launch's on
    # top of it
    install_aiter_tuned_tables()
    apply_aiter_small_moe_sort_patch()
    W = weights(x.device, 4 if timeit else 1)

    def on_the_launch_sort(w, mt, views=None):
        views = wsort.views(sbuf, sly, mt) if views is None else views
        with presort.injected(views, ids[:mt], wts[:mt], moe_out[:mt], wsort.E) as inj:
            y = experts(w, x[:mt], ids[:mt], wts[:mt], output=moe_out[:mt])
        return y, inj

    row = ctl = 0.0
    neg = float("inf")
    bad = pad = nonfinite = 0
    said = []
    for mt in (m, max(tt, m - tt), max(1, m // 2 - 1), m):
        moe_out.fill_(7.0)
        go(mt)
        torch.cuda.synchronize()
        ref = experts(W[0], x[:mt], ids[:mt], wts[:mt]).clone()
        for _ in range(3):
            again = experts(W[0], x[:mt], ids[:mt], wts[:mt])
            ctl = max(ctl, row_rel(again, ref))
        y, inj = on_the_launch_sort(W[0], mt)
        torch.cuda.synchronize()
        y = y.clone()
        # this call's own sorts: one, at the block size aiter picked for mt rows
        blocks = [bs for bs, _ in inj["sorts"]]
        said.append(
            f"{mt}:{'/'.join(map(str, blocks)) or '-'}:"
            f"{'launch' if inj['used'] else 'aiter'}"
        )
        bad += int(inj["used"] != (mt <= sort_rows))
        bad += int(len(blocks) != 1)
        bad += int(not inj["used"] and blocks == [presort.BLOCK_M])
        pad += int((moe_out[mt:] != 0).sum())
        nonfinite += int((~torch.isfinite(y.float())).sum())
        nonfinite += int(ref.float().abs().sum() == 0)
        if not inj["used"]:
            continue
        row = max(row, row_rel(y, ref))
        # the negative control: the same step with one pair dropped from the sort
        moe_out[:mt].zero_()
        y_neg, inj_neg = on_the_launch_sort(
            W[0], mt, drop_one(wsort.views(sbuf, sly, mt), sly["b"])
        )
        torch.cuda.synchronize()
        bad += int(not inj_neg["used"])
        neg = min(neg, row_rel(y_neg, ref))
    used = neg != float("inf")
    out = {"moe_sort": ",".join(said), "moe_row_ctl": ctl}
    if used:
        bound = ROW_BOUND * ctl
        bad += int(row > bound) + int(neg <= bound)
        out.update({"moe_row": row, "moe_neg": neg})
    out.update({"moe_bad": bad, "moe_pad": pad, "moe_nonfinite": nonfinite})
    if timeit:

        def own():
            return [experts(w, x, ids, wts, output=moe_out) for w in W]

        def launch():
            return [on_the_launch_sort(w, m)[0] for w in W]

        out["moe_us"] = f"{graph_us(own, len(W)):.1f}->{graph_us(launch, len(W)):.1f}"
    return out
