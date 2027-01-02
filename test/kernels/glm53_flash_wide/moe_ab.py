# SPDX-License-Identifier: Apache-2.0
"""aiter's block-FP8 experts at GLM-5.3-Flash's TP4 shapes (hidden 4096, intermediate
512, 289 experts, 9 slots, 128 x 128 scales, SiLU clamp 10) on the wide launch's
routing, on the launch's sort against the sort aiter launches itself. The experts have
random weights and run as on a server, through ``wide.Wide._experts`` and SGLang's AITER
runner. A step is the launch and its experts, for the bucket's rows and for fewer. The
steps run eager, then as one HIP graph a step size, replayed in another order:

    moe_sort     each step's rows and whose sort ran (``launch``, or why not)
    moe_row      the largest relative error of an output row against aiter's sort
    moe_row_ctl  the same between runs on aiter's sort (the down GEMM accumulates with
                 bf16 atomics): the bound is ROW_BOUND x this
    moe_neg      the negative control, a step whose sort lost its heaviest (token,
                 expert) pair: the smallest of these errors must break the bound
    moe_bad      steps not on the launch's sort, rows past the bound, controls within it
    moe_pad      nonzero elements in the output rows past a step's tokens

aiter picks its kernels as on a server, with SGLang's in-tree tuned rows installed
first. Where they take another block size than the launch's 16, aiter sorts the step
itself, which is no error: ``moe_sort`` says ``block size N``, and no control runs."""

import functools
from types import SimpleNamespace

import torch
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import shuffle_weight
from sglang.srt.layers.moe.moe_runner.aiter import (
    AiterMoeQuantInfo,
    AiterQuantType,
    AiterRunnerCore,
    pre_permute_standard_to_aiter,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKConfig
from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

from sgl_amd_mono.glm53_flash import wide
from sgl_amd_mono.glm53_flash.gfx950.config import HIDDEN
from sgl_amd_mono.glm53_flash.gfx950.wide import sort as wsort

INTER, LIMIT, BLOCK = 512, 10.0, 128
# the launch's sort changes no arithmetic: a step on it differs from one on aiter's sort
# as two on aiter's do
ROW_BOUND = 2.0


@functools.cache
def weights(dev):
    """Random block-FP8 experts in aiter's shuffled layout: (gate | up, its scales),
    (down, its scales)."""
    gen = torch.Generator(device=dev).manual_seed(31)
    pairs = []
    for n, k in ((2 * INTER, HIDDEN), (HIDDEN, INTER)):
        t = torch.randn(
            wsort.E, n // BLOCK, BLOCK, k // BLOCK, BLOCK, device=dev, generator=gen
        )
        s = t.abs().amax(dim=(2, 4), keepdim=True) / 448.0
        w = (t / s).to(torch.float8_e4m3fn).view(wsort.E, n, k)
        w = shuffle_weight(w, layout=(16, 16)).contiguous()
        w.is_shuffled = True
        pairs.append((w, s.view(wsort.E, n // BLOCK, k // BLOCK).contiguous()))
    return pairs


class Experts:
    """The random experts on SGLang's AITER runner, as its FusedMoE runs them."""

    def __init__(self, dev):
        (self.w13_weight, s13), (w2, s2) = weights(dev)
        self.runner = AiterRunnerCore(MoeRunnerConfig(activation="silu"))
        self.info = AiterMoeQuantInfo(
            w13_weight=self.w13_weight,
            w2_weight=w2,
            quant_type=AiterQuantType.PER_128X128,
            w13_scale=s13,
            w2_scale=s2,
            swiglu_limit=LIMIT,
            fused_moe_kwargs={"gate_mode": GateMode.SEPARATED.value},
        )

    def __call__(self, x, topk):
        x = StandardDispatchOutput(x, None, topk)
        x = pre_permute_standard_to_aiter(x, self.info, self.runner.config, {})
        return self.runner.run(x, self.info, {}).hidden_states


def row_rel(a, b):
    """The largest relative error of a row (a token's outputs)."""
    a, b = a.float(), b.float()
    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-30)).max().item()


def lose_a_pair(sbuf, sly, mt):
    """The sort with its heaviest pair turned to pad (id ``b``, weight 0)."""
    sbuf = sbuf.clone()
    v = wsort.views(sbuf, sly, mt)
    row = int(v["sorted_weights"].argmax())
    v["sorted_token_ids"][row], v["sorted_weights"][row] = sly["b"], 0.0
    return sbuf


def check(go, x, ids, wts, sbuf, sly, moe_out, m, tt):
    """``go(mt)`` launches a step of ``mt`` tokens, which writes ``x``, ``ids``,
    ``wts``, the sort in ``sbuf`` and the zeroed ``moe_out``."""
    install_aiter_tuned_tables()
    experts = Experts(x.device)
    topk = SimpleNamespace(topk_config=TopKConfig(wsort.TOPK))
    moe = SimpleNamespace(experts=experts, topk=topk)
    ly = SimpleNamespace(i=0, moe=moe, module=SimpleNamespace(mlp=moe))
    w = object.__new__(wide.Wide)
    w.moe_out = None
    cur = dict(x_f=x, ids=ids, wts=wts, moe=moe_out)
    said, row, ctl, neg, pad = [], [], [], [], 0

    def step(mt):
        """Returns why the experts did not run on the launch's sort, or None."""
        go(mt)
        w.moe_sorts = {}
        w._experts(ly, cur, mt, dict(sbuf=sbuf, sly=sly))
        return w.moe_sorts.get(mt, "not handed over")

    def compare(mt, why):
        """The step just run, its output in ``moe_out``, against aiter's sort."""
        nonlocal pad
        torch.cuda.synchronize()
        said.append((mt, why))
        got = moe_out[:mt].clone()
        pad += int((moe_out[mt:] != 0).sum())
        routed = StandardTopKOutput(wts[:mt], ids[:mt], None)
        ref, *again = [experts(x[:mt], routed) for _ in range(4)]
        ctl.extend(row_rel(y, ref) for y in again)
        row.append(row_rel(got, ref))
        if why is None:
            moe_out.zero_()
            w._experts(ly, cur, mt, dict(sbuf=lose_a_pair(sbuf, sly, mt), sly=sly))
            neg.append(row_rel(moe_out[:mt], ref))

    sizes = (m, max(tt, m - tt), max(1, m // 2 - 1))
    for mt in (*sizes, m):
        moe_out.fill_(7.0)
        compare(mt, step(mt))
    graphs = []
    for mt in sizes:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            why = step(mt)
        graphs.append((mt, graph, why))
    for mt, graph, why in (*reversed(graphs), *graphs):
        moe_out.fill_(7.0)
        graph.replay()
        compare(mt, why)
    bound = ROW_BOUND * max(ctl)
    bad = sum(bool(why) and not why.startswith("block size") for _, why in said)
    # a NaN is past the bound
    bad += sum(not r <= bound for r in row) + sum(not n > bound for n in neg)
    return {
        "moe_sort": ",".join(f"{mt}:{why or 'launch'}" for mt, why in said),
        "moe_row": max(row),
        "moe_row_ctl": max(ctl),
        "moe_neg": min(neg, default=float("inf")),
        "moe_bad": bad,
        "moe_pad": pad,
    }
