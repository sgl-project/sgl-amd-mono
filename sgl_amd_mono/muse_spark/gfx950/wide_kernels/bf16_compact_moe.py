# SPDX-License-Identifier: Apache-2.0
"""Stream the BF16 expert weights of layers 0 and 61 in the loaded EP8 layout.

Return one unweighted row per local (token, slot) for the same TP8
finalize and reduction used by the MXFP4 layers.
"""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.moe.mxfp4_compact_a4_moe import _route_quant_a4

SGLANG_READS = {
    "kernels/ops/moe/mxfp4_compact_a4_moe.py": (
        "_route_quant_a4",
        "_route_quant_a4(LOAD)",
    ),
}

MIN_ROWS = 8
MAX_ROWS = 512
BLOCK_M = 16


@triton.jit
def _expert_bf16(
    A,
    W,
    SORTED,
    EXPERT,
    OUT,
    ROWS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ACT: tl.constexpr,
    BM: tl.constexpr,
):
    expert_block, n_block = tl.program_id(1), tl.program_id(0)
    expert = tl.load(EXPERT + expert_block)
    if expert >= 0:
        slot = tl.load(SORTED + expert_block * BM + tl.arange(0, BM))
        valid = slot < ROWS
        src = slot // 8 if ACT else slot
        n = n_block * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        wn: tl.constexpr = 8192 if ACT else 4096
        w_base = W + expert.to(tl.int64) * (wn * 4096)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        if ACT:
            up = tl.zeros((BM, BN), dtype=tl.float32)
        for kt in range(4096 // BK):
            k0 = kt * BK
            a = tl.load(
                A + src[:, None] * 4096 + k0 + kk[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            w = tl.load(
                w_base + n[None, :].to(tl.int64) * 4096 + (k0 + kk)[:, None],
                cache_modifier=".cs",
            )
            acc = tl.dot(a, w, acc)
            if ACT:
                wu = tl.load(
                    w_base
                    + (n + 4096)[None, :].to(tl.int64) * 4096
                    + (k0 + kk)[:, None],
                    cache_modifier=".cs",
                )
                up = tl.dot(a, wu, up)
        if ACT:
            out = (acc * tl.sigmoid(acc) * up).to(tl.bfloat16)
            tl.store(OUT + slot[:, None] * 4096 + n[None, :], out, mask=valid[:, None])
        else:
            tl.store(
                OUT + slot[:, None] * 4096 + n[None, :],
                acc.to(tl.bfloat16),
                mask=valid[:, None],
            )


def compact_bf16_applies(m: int, h: int, w13: torch.Tensor, w2: torch.Tensor) -> bool:
    e = w13.shape[0]
    return (
        MIN_ROWS <= m <= MAX_ROWS
        and h == 4096
        and e in (32, 64)
        and w13.shape == (e, 8192, 4096)
        and w2.shape == (e, 4096, 4096)
        and w13.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and w13.is_contiguous()
        and w2.is_contiguous()
    )


@triton.jit
def _striped_bf16_down(
    x,
    w,
    sid,
    eid,
    out,
    rows: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
):
    # Share the gate/up queue. Map adjacent workgroups to disjoint column
    # stripes; expert, slot, and K order all stay fixed.
    pid, block = tl.program_id(0), tl.program_id(1)
    stripes: tl.constexpr = 2 if bm == 32 else 4
    column = pid % stripes * (4096 // bn // stripes) + pid // stripes
    delta = (column - pid) * bn
    if tl.load(eid + block) >= 0:
        weight = w + delta * 4096
        if bm == 64:
            # Sorted slots are padded with 'rows'. A final block with no
            # 17th slot only needs one 16-row MFMA tile.
            if tl.load(sid + block * bm + 16) < rows:
                _expert_bf16(x, weight, sid, eid, out + delta, rows, bn, bk, False, bm)
            else:
                tail = sid + block * (bm - 16)
                _expert_bf16(x, weight, tail, eid, out + delta, rows, bn, bk, False, 16)
        else:
            _expert_bf16(x, weight, sid, eid, out + delta, rows, bn, bk, False, bm)


def compact_bf16_experts(
    x: torch.Tensor,
    ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    local_start: int,
) -> torch.Tensor:
    """Per-(token, slot) expert outputs BF16 ``[M * 8, 4096]`` for the 32 or 64 local BF16 experts."""
    m, h = ids.shape[0], w2.shape[1]
    if not (
        compact_bf16_applies(m, h, w13, w2)
        and ids.shape == (m, 8)
        and x.dtype == torch.bfloat16
        and x.shape == (m, h)
    ):
        raise ValueError(
            f"compact BF16 MoE requires {MIN_ROWS} <= M <= {MAX_ROWS}, top-8, local32/local64 BF16 4096x4096 experts"
        )
    dev = ids.device
    if not x.is_contiguous():
        x = x.contiguous()
    ids32 = ids.to(torch.int32).contiguous()
    # A hot expert in a wide verify can have hundreds of slots. Stream one
    # weight tile for 64 slots and keep one pipeline stage to fit in LDS.
    e_local = w13.shape[0]
    bm = BLOCK_M
    if e_local == 32:
        if m >= 128:
            bm = 64
        elif m == 64:
            bm = 32
    rows = m * 8
    cap = rows + e_local * (bm - 1)
    nb = triton.cdiv(cap, bm)
    sid = torch.empty(cap, device=dev, dtype=torch.int32)
    eid = torch.empty(nb, device=dev, dtype=torch.int32)
    inter = torch.empty((rows, 4096), device=dev, dtype=torch.bfloat16)
    y = torch.empty((rows, h), device=dev, dtype=torch.bfloat16)
    s_pow2 = triton.next_power_of_2(rows)
    per_e = triton.next_power_of_2(triton.cdiv(rows, bm))
    # QUANT=False: only scatter local routes into blocks; dummy pointers are never dereferenced.
    _route_quant_a4[(e_local,)](
        ids32,
        sid,
        eid,
        x,
        x,
        x,
        None,  # LOAD: no per-expert load counts
        m,
        local_start,
        e_local,
        s_pow2,
        per_e,
        bm,
        nb,
        triton.next_power_of_2(nb),
        False,
        num_warps=4,
    )
    _expert_bf16[(64, nb)](
        x,
        w13,
        sid,
        eid,
        inter,
        rows,
        64,
        256,
        True,
        bm,
        num_warps=4,
        num_stages=1 if bm >= 32 else 2,
        matrix_instr_nonkdim=16,
    )
    if bm >= 32:
        bn, bk, stages = (128, 64, 2) if bm == 32 else (64, 128, 3)
        _striped_bf16_down[(4096 // bn, nb)](
            inter,
            w2,
            sid,
            eid,
            y,
            rows,
            bm,
            bn,
            bk,
            num_warps=4,
            num_stages=stages,
            matrix_instr_nonkdim=16,
        )
    else:
        _expert_bf16[(64, nb)](
            inter,
            w2,
            sid,
            eid,
            y,
            rows,
            64,
            256,
            False,
            bm,
            num_warps=4,
            num_stages=2,
            matrix_instr_nonkdim=16,
        )
    return y
