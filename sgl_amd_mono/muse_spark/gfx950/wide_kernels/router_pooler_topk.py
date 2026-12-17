# SPDX-License-Identifier: Apache-2.0
"""Joint FP8 pooler and BF16 router for Muse Spark TP8 verify.

The last 512 rows of the packed weight are the two BF16 parts of the
router. Keep its reduction order independent of the FP8 pooler tiling.
"""

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op
from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import _bm

SGLANG_READS = {"kernels/ops/gemm/bf16_tiled_small_m_gemm.py": ("_bm",)}


@triton.jit
def _router_split_sum(ptr, rmask, STRIDE, SK: tl.constexpr):
    """Sum over the SK split-K partials ``ptr + s * STRIDE`` of router logits in the order of a tl.sum over a
    [SK, 256] tile on 4 warps (split s paired with s + SK / 2 first), written out elementwise so the result does not
    depend on the caller's layout."""
    p0 = tl.load(ptr, rmask, other=0)
    if SK == 1:
        total = p0
    elif SK == 2:
        total = p0 + tl.load(ptr + STRIDE, rmask, other=0)
    elif SK == 4:
        p1 = tl.load(ptr + STRIDE, rmask, other=0)
        p2 = tl.load(ptr + 2 * STRIDE, rmask, other=0)
        p3 = tl.load(ptr + 3 * STRIDE, rmask, other=0)
        total = (p0 + p2) + (p1 + p3)
    else:
        tl.static_assert(SK == 8)
        p1 = tl.load(ptr + STRIDE, rmask, other=0)
        p2 = tl.load(ptr + 2 * STRIDE, rmask, other=0)
        p3 = tl.load(ptr + 3 * STRIDE, rmask, other=0)
        p4 = tl.load(ptr + 4 * STRIDE, rmask, other=0)
        p5 = tl.load(ptr + 5 * STRIDE, rmask, other=0)
        p6 = tl.load(ptr + 6 * STRIDE, rmask, other=0)
        p7 = tl.load(ptr + 7 * STRIDE, rmask, other=0)
        total = ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7))
    return total


@triton.jit
def _joint_epilogue(
    P,
    BIAS,
    NORM,
    SCORES,
    IDS,
    Y,
    Q,
    QS,
    XS,
    WS,
    M: tl.constexpr,
    SK: tl.constexpr,
    MULT: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    QUANT: tl.constexpr,
    FP8: tl.constexpr,
    RW: tl.constexpr,
    COUNTS=None,
    SLOTS=None,
    QUEUE=None,
    PAD: tl.constexpr = 0,
    TILE: tl.constexpr = 0,
    PITCH: tl.constexpr = 0,
    START: tl.constexpr = 0,
    PEERS=None,
    ROUTE_OFFSET=0,
):
    # Programs [0, ceil(M / RW)) route RW rows each, one row per wave (RW = num_warps): the top-8 loop's reductions
    # stay inside a wave (DPP, no cross-wave LDS round trips), which made the one-row-per-program routing the
    # epilogue's critical path. The logits are summed in the order the [SK, 256] tl.sum used, and every step past
    # them is exact, so ids and scores are unchanged. The remaining M programs normalize one pooled row each.
    pid = tl.program_id(0)
    ROUTERS: tl.constexpr = (M + RW - 1) // RW
    s = tl.arange(0, SK)
    if pid < ROUTERS:
        m = pid * RW + tl.arange(0, RW)
        n = tl.arange(0, 256)
        rmask = (m < M)[:, None]
        base = P + m[:, None] * 4608 + n[None, :]
        logits = _router_split_sum(
            base + 4096, rmask, M * 4608, SK
        ) + _router_split_sum(base + 4352, rmask, M * 4608, SK)
        scores = tl.sigmoid(logits * MULT)
        biased = scores + tl.load(BIAS + n)[None, :]
        slots = tl.arange(0, 8)[None, :]
        ids = tl.full((RW, 8), 0, tl.int32)
        selected = tl.full((RW, 8), 0, tl.float32)
        denominator = tl.full((RW,), 0, tl.float32)
        for j in tl.static_range(8):
            # tl.argmax (first maximum) as max + min index, two single-operand reductions; equal for non-NaN rows.
            best = tl.max(biased, axis=1)
            idx = tl.min(tl.where(biased == best[:, None], n[None, :], 256), axis=1)
            hit = n[None, :] == idx[:, None]
            score = tl.sum(tl.where(hit, scores, 0), axis=1)
            denominator += score
            biased = tl.where(hit, -float("inf"), biased)
            ids = tl.where(slots == j, idx[:, None], ids)
            selected = tl.where(slots == j, score[:, None], selected)
        out = m[:, None] * 8 + slots
        if TILE:
            # The first route of a tile publishes a dense block index. All
            # writes finish before the following expert GEMM reads the queue.
            expert = ids - START
            local = rmask & (expert >= 0) & (expert < 32)
            pos = tl.atomic_add(COUNTS + expert, 1, mask=local, sem="relaxed")
            dest = expert * PAD + pos
            tl.store(SLOTS + dest, out, local)
            first = local & (pos % TILE == 0)
            tail = COUNTS + tl.full((RW, 8), 32, tl.int32)
            ordinal = tl.atomic_add(tail, 1, mask=first, sem="relaxed")
            tl.store(QUEUE + ordinal, expert, first)
            tl.store(QUEUE + PITCH + ordinal, dest // TILE, first)
        weight = selected * (SCALE / (denominator + 1e-15))[:, None]
        if PEERS is None:
            tl.store(IDS + out, ids, rmask)
            tl.store(SCORES + out, weight, rmask)
        else:
            # Each peer has the same two [8, M, 8] planes. Write the
            # owner's rows to all eight before the gather starts.
            tl.static_assert(M % RW == 0)
            start = tl.load(PEERS + tl.arange(0, 8)) + ROUTE_OFFSET
            addr = start[:, None, None] + 4 * out[None, :, :]
            tl.store(addr.to(tl.pointer_type(tl.int32)), ids[None, :, :])
            scores_ptr = addr.to(tl.pointer_type(tl.float32)) + 64 * M
            tl.store(scores_ptr, weight[None, :, :])
    else:
        row = pid - ROUTERS
        dn = tl.arange(0, 4096)
        partial = tl.load(P + s[:, None] * M * 4608 + row * 4608 + dn[None, :])
        value = tl.sum(partial, axis=0)
        if FP8:
            # FP8 pooler tiles: the row's activation scale and the per-output-channel weight scale.
            value = value * tl.load(XS + row) * tl.load(WS + dn)
        value = value.to(tl.bfloat16).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(value * value, axis=0) / 4096 + EPS)
        result = value * rstd * tl.load(NORM + dn).to(tl.float32)
        if Y is not None:
            tl.store(Y + row * 4096 + dn, result)
        if QUANT:
            # Shards only send the packed row. Keep the BF16 rounding even
            # without a BF16 store. The gfx950 pack uses the same E2M1 RNE.
            q, qs = _mxfp4_quant_op(
                result.to(tl.bfloat16).to(tl.float32)[None, :],
                4096,
                1,
                32,
                0,
                Y is None,
            )
            tl.store(Q + row * 2048 + tl.arange(0, 2048), tl.reshape(q, (2048,)))
            tl.store(QS + row * 128 + tl.arange(0, 128), tl.reshape(qs, (128,)))


# Warps per epilogue program: a pooler program sums a 4096-wide row over SK partials (64 KB at SK 4), a router
# program routes this many rows (one per wave).
JOINT_EPILOGUE_WARPS = 4


def _joint_finish(
    partial,
    sk,
    m,
    bias,
    norm,
    multiplier,
    scale,
    eps,
    quant_out,
    fp8_scales=None,
    route_out=None,
    queue=None,
    broadcast=None,
):
    """The shared epilogue over the joint partials ``[SK, M, 4608]``; ``fp8_scales`` = (row activation scales,
    pooler channel scales) when the pooler tiles came from the FP8 GEMM."""
    assert partial.dtype == torch.float32 and sk in (1, 2, 4, 8)
    assert partial.shape == (sk, m, 4608) and partial.is_contiguous()
    if route_out is None:
        scores = torch.empty((m, 8), device=partial.device, dtype=torch.float32)
        ids = torch.empty((m, 8), device=partial.device, dtype=torch.int32)
    else:
        scores, ids = route_out
    # With both output pairs supplied the entire shard packet is in place.
    expert_input = None
    if route_out is None or quant_out is None:
        expert_input = torch.empty(
            (m, 4096), device=partial.device, dtype=torch.bfloat16
        )
    if broadcast is not None:
        assert route_out is not None and queue is None
    peers, offset = broadcast or (None, 0)
    rw = JOINT_EPILOGUE_WARPS
    _joint_epilogue[(triton.cdiv(m, rw) + m,)](
        partial,
        bias,
        norm,
        scores,
        ids,
        expert_input,
        *(quant_out or (expert_input, expert_input)),
        *(fp8_scales or (expert_input, expert_input)),
        m,
        sk,
        multiplier,
        scale,
        eps,
        quant_out is not None,
        fp8_scales is not None,
        rw,
        *(queue.args() if queue is not None else ()),
        PEERS=peers,
        ROUTE_OFFSET=offset,
        num_warps=rw,
    )
    return scores, ids, expert_input


# BM -> (TILE_M, BN, BK, SK, warps, stages, BN_R, BK_R, waves_per_eu or 0, R_MS).
FP8_JOINT = {
    16: (32, 128, 256, 4, 8, 3, 32, 128, 0, 1),
    32: (32, 128, 256, 4, 8, 3, 32, 128, 0, 1),
    64: (64, 128, 256, 4, 4, 3, 32, 128, 0, 1),
    128: (128, 128, 128, 4, 4, 3, 32, 128, 0, 1),
    256: (256, 128, 128, 4, 8, 3, 64, 128, 0, 2),
    512: (256, 128, 128, 4, 8, 3, 64, 128, 0, 2),
}


def _xcd_map(m: int) -> int:
    if m <= 40:
        return 1
    if m <= 96 or m > 216:
        return 2
    return 0


@triton.jit
def _joint_fp8_partial(
    XQ,
    X,
    WQ,
    WR,
    P,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    POOLER_TILES: tl.constexpr,
    BN_R: tl.constexpr,
    BK_R: tl.constexpr,
    R_MS: tl.constexpr,
    XCD_MAP: tl.constexpr = 0,
    COUNTS=None,
    SLOTS=None,
    QUEUE=None,
    PAD: tl.constexpr = 0,
    TILE: tl.constexpr = 0,
    PITCH: tl.constexpr = 0,
    START: tl.constexpr = 0,
):
    N: tl.constexpr = 4608
    K: tl.constexpr = 8192
    KT_PER: tl.constexpr = K // BK // SK
    KT_R: tl.constexpr = K // BK_R // SK
    pid0, pid1, pm = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    # XCD-aware program-ID remap. The hardware deals workgroups round-robin over the 8 XCDs by linear ID
    # hw = pid0 + G0*pid1 (+ G0*SK*pid2; G0*SK % 8 == 0 keeps hw % 8 the XCD and each pm slab a separate bijection).
    # Canonically XCD x gets every pk for pn = x mod 8, so every XCD streams the whole activation into its own L2.
    #   XCD_MAP 1: XCD x owns one K slice (pk = x // 2): activation L2 traffic / 4. Best at small M.
    #   XCD_MAP 2: each XCD owns 2 K slices, each pk is spread over 4 XCDs, and every XCD keeps the canonical
    #              16 pooler + 8 router mix with pooler dispatched first. Halves the activation traffic without the
    #              SK-sum slowdown map 1 causes at larger M.
    # Every map is a bijection onto (pn, pk), so results are bitwise identical to the canonical order.
    G0: tl.constexpr = POOLER_TILES + R_MS * (512 // BN_R)
    if XCD_MAP == 1 and (G0 * SK) % 8 == 0:
        PER: tl.constexpr = G0 * SK // 8
        hw = pid0 + G0 * pid1
        lin = (hw % 8) * PER + hw // 8
        pn = lin % G0
        pk = lin // G0
    elif XCD_MAP == 2 and SK == 4 and G0 % 4 == 0:
        hw = pid0 + G0 * pid1
        xcd = hw % 8
        j = hw // 8
        pk = 2 * (xcd % 2) + j % 2
        pn = 4 * (j // 2) + xcd // 2
    else:
        pn = pid0
        pk = pid1
    k0 = pk * (K // SK)
    if pn < POOLER_TILES:
        # FP8 pooler tile: (BM, BN) over this program's K slice.
        m = pm * BM + tl.arange(0, BM)
        n = pn * BN + tl.arange(0, BN)
        kk = k0 + tl.arange(0, BK)
        xq_ptr = XQ + m[:, None] * K + kk[None, :]
        wq_ptr = WQ + n[None, :].to(tl.int64) * K + kk[:, None]
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in range(KT_PER):
            aq = tl.load(xq_ptr, mask=m[:, None] < M, other=0.0)
            bq = tl.load(wq_ptr, cache_modifier=".cg")
            acc = tl.dot(aq, bq, acc)
            xq_ptr += BK
            wq_ptr += BK
        tl.store(P + pk * M * N + m[:, None] * N + n[None, :], acc, mask=m[:, None] < M)
    else:
        # BF16 router tile: its own (BN_R, BK_R) and an R_MS-way row split of the M tile, so router programs (whose
        # bf16 A slice dominates their bytes) stay no longer than the pooler programs.
        RT: tl.constexpr = 512 // BN_R
        BM_R: tl.constexpr = BM // R_MS
        r = pn - POOLER_TILES
        nt = r % RT
        ms = r // RT
        mr = pm * BM + ms * BM_R + tl.arange(0, BM_R)
        nr = nt * BN_R + tl.arange(0, BN_R)
        kr = k0 + tl.arange(0, BK_R)
        x_ptr = X + mr[:, None] * K + kr[None, :]
        wr_ptr = WR + nr[None, :].to(tl.int64) * K + kr[:, None]
        accr = tl.zeros((BM_R, BN_R), tl.float32)
        for _ in range(KT_R):
            ax = tl.load(x_ptr, mask=mr[:, None] < M, other=0.0)
            bx = tl.load(wr_ptr, cache_modifier=".cg")
            accr = tl.dot(ax, bx, accr)
            x_ptr += BK_R
            wr_ptr += BK_R
        tl.store(
            P + pk * M * N + mr[:, None] * N + (nr + 4096)[None, :],
            accr,
            mask=mr[:, None] < M,
        )
    if TILE:
        # Reserve an independent slot list per expert. Even repeated IDs
        # from graph warmup fit: PAD covers all 8 * M slots, not just M.
        if (pid0 < 32) & (pid1 == 0) & (pm == 0):
            tl.store(COUNTS + pid0, 0)
            if pid0 == 0:
                tl.store(COUNTS + 32, 0)
            tl.store(QUEUE + pid0 * (PITCH // 32) + tl.arange(0, PITCH // 32), -1)
            tl.store(SLOTS + pid0 * PAD + tl.arange(0, PAD), M * 8)


def joint_router_pooler_topk_fp8(
    xq,
    xs,
    x,
    packed,
    pooler_fp8,
    bias,
    norm,
    multiplier,
    scale,
    eps,
    quant_out=None,
    route_out=None,
    queue=None,
    broadcast=None,
):
    """Write a shard packet in place when both output pairs are supplied."""
    m, k = x.shape
    assert k == 8192 and packed.shape == (4608, 8192) and xq.shape == x.shape
    wq, ws = pooler_fp8
    tile_m, bn, bk, sk, warps, stages, bn_r, bk_r, wpe, r_ms = FP8_JOINT[_bm(m)]
    partial = torch.empty((sk, m, 4608), device=x.device, dtype=torch.float32)
    extra = {"waves_per_eu": wpe} if wpe else {}
    _joint_fp8_partial[(4096 // bn + r_ms * (512 // bn_r), sk, triton.cdiv(m, tile_m))](
        xq,
        x,
        wq,
        packed[4096:],
        partial,
        m,
        tile_m,
        bn,
        bk,
        sk,
        4096 // bn,
        bn_r,
        bk_r,
        r_ms,
        _xcd_map(m),
        *(queue.args() if queue is not None else ()),
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=16,
        **extra,
    )
    return _joint_finish(
        partial,
        sk,
        m,
        bias,
        norm,
        multiplier,
        scale,
        eps,
        quant_out,
        (xs, ws),
        route_out,
        queue,
        broadcast,
    )
