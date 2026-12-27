# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Fused routed and shared experts through 768 rows."""

import torch

from ..common.launch import run_compiled
from .kernels.sort_a16w4 import max_sorted_rows, moe_sort_a16w4


def a4w4_experts(
    x_quant, w13, w2, scales, topk_weights, topk_ids, *, shared, id_rows=False
):
    xq, xs = x_quant
    n = xq.shape[0]
    if not 1 <= n <= 768 or (id_rows and n not in (32, 64)):
        raise ValueError("invalid fused MoE row count")

    if n <= 16:
        rows = n * 4 * 16
        wt = topk_weights.view(-1)
    elif id_rows:
        rows = max_sorted_rows(n, 128, 4, 16)
        eids = torch.empty(rows // 16 + 1, device=xq.device, dtype=torch.int32)
        nv = torch.empty(rows, device=xq.device, dtype=torch.int32)
        ids, wt = topk_ids.view(-1), topk_weights.view(-1)
    else:
        ids, wt, eids, nv = moe_sort_a16w4(
            topk_ids, topk_weights, 128, 32, pair_meta=True
        )
        rows = ids.numel()
    q = torch.empty((rows, 384), device=xq.device, dtype=torch.uint8)
    s = torch.empty((rows, 24), device=xq.device, dtype=torch.uint8)
    out = torch.empty((n, 4, 6144), device=xq.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream()
    q8, s8, sw = shared
    hq = torch.empty((n, 768), device=xq.device, dtype=torch.uint8)
    hs = torch.empty((n, 24), device=xq.device, dtype=torch.uint8)
    sh_out = torch.empty((n, 6144), device=xq.device, dtype=torch.bfloat16)

    if n <= 16:
        from .kernels.inline_fused import a4w4_experts_inline_fused

        _tn2 = 512 if n <= 8 else 256
        return a4w4_experts_inline_fused(
            xq,
            xs,
            w13,
            w2,
            scales,
            topk_ids,
            wt,
            q8,
            s8,
            sw,
            rows=rows,
            q=q,
            s=s,
            out=out,
            hq=hq,
            hs=hs,
            sh_out=sh_out,
            stream=stream,
            kw=1,
            tn2=_tn2,
            pf1=3,
            pf2=2,
            w_cm=2,
            ws_cm=0,
            sh_cm=0,
        )

    if id_rows:
        from .kernels.id_chain import compile_id_down_final, compile_id_gate_final

        _sh_bm = n // 2
        _id_sh_tn = 128 if n == 32 else 256
        _up = compile_id_gate_final(
            sh_bm=_sh_bm, sh_pf=1, ep_mode="ser" if n == 32 else "par2"
        )
        _down = compile_id_down_final(sh_bm=_sh_bm, sh_tn=_id_sh_tn, pf=3)
        run_compiled(
            _up,
            xq.view(-1),
            xs.view(torch.uint8).view(-1),
            w13.view(-1),
            scales.w13.view(-1),
            q.view(-1),
            s.view(-1),
            ids,
            eids,
            nv,
            q8.view(-1),
            s8.view(-1),
            sw.w13.view(-1),
            sw.s13.view(-1),
            hq.view(-1),
            hs.view(-1),
            n,
            rows,
            48,
            stream,
        )
        _nsh_down = (n + _sh_bm - 1) // _sh_bm * (6144 // _id_sh_tn)
        run_compiled(
            _down,
            q.view(-1),
            s.view(-1),
            w2.view(-1),
            scales.w2.view(-1),
            out.view(-1),
            nv,
            wt,
            eids,
            nv,
            hq.view(-1),
            hs.view(-1),
            sw.w2.view(-1),
            sw.s2.view(-1),
            sh_out.view(-1),
            n,
            rows,
            _nsh_down,
            stream,
        )
        return out, sh_out

    from .kernels.fused_bm32_kw1 import a4w4_experts_fused_kw

    _sh_kw = 4 if n <= 128 else (2 if n <= 224 else 1)
    _kw1 = 2 if 225 <= n <= 304 else 1
    return a4w4_experts_fused_kw(
        xq,
        xs,
        w13,
        w2,
        scales,
        ids,
        wt,
        eids,
        nv,
        q8,
        s8,
        sw,
        rows=rows,
        q=q,
        s=s,
        out=out,
        hq=hq,
        hs=hs,
        sh_out=sh_out,
        stream=stream,
        kw1=_kw1,
        tn2=512,
        w_cm=2,
        ws_cm=0,
        sh_cm=0,
        pf2_g1=False,
        pf2_g2=True,
        sh_kw=_sh_kw,
        sh_bm=32,
        sh_tn2=512,
        sh_spread=True,
    )
