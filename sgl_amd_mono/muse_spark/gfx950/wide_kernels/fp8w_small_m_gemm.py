# SPDX-License-Identifier: Apache-2.0
"""TP8 FP8 unpool projection: split K at small M, otherwise scale inside the GEMM."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_rowmajor_partial(
    X,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    XCD: tl.constexpr = 0,
):
    pid0, pid1 = tl.program_id(0), tl.program_id(1)
    G0: tl.constexpr = N // BN
    if XCD == 1 and (G0 * SK) % 8 == 0:
        hw = pid0 + G0 * pid1
        per: tl.constexpr = G0 * SK // 8
        lin = (hw % 8) * per + hw // 8
        pn = lin % G0
        pk = lin // G0
    else:
        pn, pk = pid0, pid1
    KT_PER: tl.constexpr = K // BK // SK
    m = tl.arange(0, BM)
    kk = tl.arange(0, BK)
    n = pn * BN + tl.arange(0, BN)
    bp = W + n[None, :].to(tl.int64) * K + (pk * KT_PER * BK + kk)[:, None]
    ap = X + m[:, None] * K + (pk * KT_PER * BK + kk)[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(KT_PER):
        a = tl.load(ap, mask=m[:, None] < M, other=0.0)
        b = tl.load(bp, cache_modifier=".cs")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    tl.store(P + pk * M * N + m[:, None] * N + n[None, :], acc, mask=m[:, None] < M)


@triton.jit
def _fp8_rowmajor_3d(
    X,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    DIRECT_SCALE: tl.constexpr,
    XS,
    WS,
):
    pn, pk, pm = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    KT_PER: tl.constexpr = K // BK // SK
    m = pm * BM + tl.arange(0, BM)
    kk = tl.arange(0, BK)
    n = pn * BN + tl.arange(0, BN)
    bp = W + n[None, :].to(tl.int64) * K + (pk * KT_PER * BK + kk)[:, None]
    ap = X + m[:, None] * K + (pk * KT_PER * BK + kk)[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(KT_PER):
        a = tl.load(ap, mask=m[:, None] < M, other=0.0)
        b = tl.load(bp, cache_modifier=".cs")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    if DIRECT_SCALE:
        xs = tl.load(XS + m, mask=m < M, other=0.0)
        ws = tl.load(WS + n)
        y = (acc * xs[:, None] * ws[None, :]).to(tl.bfloat16)
        tl.store(P + m[:, None] * N + n[None, :], y, mask=m[:, None] < M)
    else:
        tl.store(P + pk * M * N + m[:, None] * N + n[None, :], acc, mask=m[:, None] < M)


def fp8_gemm(xq, xs, fp8_weight):
    wq, ws = fp8_weight
    m, k = xq.shape
    n = wq.shape[0]
    assert (n, k) == (8192, 4096) and 128 < m <= 512
    bm, bn = (128, 64) if m <= 256 else ((128, 128) if m <= 320 else (256, 64))
    y = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
    _fp8_rowmajor_3d[(n // bn, 1, triton.cdiv(m, bm))](
        xq,
        wq,
        y,
        m,
        n,
        k,
        bm,
        bn,
        128,
        1,
        True,
        xs,
        ws,
        num_warps=4,
        num_stages=3,
        matrix_instr_nonkdim=16,
    )
    return y


def fp8_gemm_partials(xq, fp8_weight):
    """Two FP32 K halves, scaled after summing in the FFN boundary."""
    wq, ws = fp8_weight
    m, k = xq.shape
    n = wq.shape[0]
    assert (n, k) == (8192, 4096) and 16 <= m <= 128
    bm = triton.next_power_of_2(m)
    partials = torch.empty((2, m, n), device=xq.device, dtype=torch.float32)
    _fp8_rowmajor_partial[(n // 64, 2)](
        xq,
        wq,
        partials,
        m,
        n,
        k,
        bm,
        64,
        256,
        2,
        num_warps=4 if bm == 16 else 8,
        num_stages=3,
        matrix_instr_nonkdim=16,
    )
    return partials, ws, 2


def bf16_unpool_partials(x, weight, out=None):
    """Two FP32 K halves of BF16 unpool ``x @ weight.T`` ([M, 4096] @ [8192, 4096].T)."""
    m, k = x.shape
    n = weight.shape[0]
    assert (n, k) == (8192, 4096) and x.dtype == weight.dtype == torch.bfloat16
    bm = min(64, max(16, triton.next_power_of_2(m)))
    bn = 64
    bk = 256 if bm <= 32 else 128
    warps = 4 if bm <= 32 else 8
    partials = (
        out
        if out is not None
        else torch.empty((2, m, n), device=x.device, dtype=torch.float32)
    )
    if m <= 64:
        _fp8_rowmajor_partial[(n // bn, 2)](
            x,
            weight,
            partials,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            2,
            1 if bm <= 32 else 0,
            num_warps=warps,
            num_stages=3,
            matrix_instr_nonkdim=16,
        )
    else:
        _fp8_rowmajor_3d[(n // bn, 2, triton.cdiv(m, bm))](
            x,
            weight,
            partials,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            2,
            False,
            x,
            x,
            num_warps=warps,
            num_stages=3,
            matrix_instr_nonkdim=16,
        )
    return partials
