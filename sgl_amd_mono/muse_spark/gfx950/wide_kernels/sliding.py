# SPDX-License-Identifier: Apache-2.0
"""Muse BF16 sliding-window verify on TP8. Keep the reference split boundaries."""

import ctypes
from pathlib import Path

import torch
import triton
import triton.language as tl

from . import hip


class _WindowArgs(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "partial",
            "positions",
            "cosine",
            "slots",
            "swa_map",
            "k",
            "v",
            "lengths",
            "table",
            "ks",
            "vs",
            "output",
        )
    ] + [
        ("pitch", ctypes.c_int),
        ("wide_loc", ctypes.c_int),
        ("eps", ctypes.c_float),
        ("qscale", ctypes.c_float),
    ]


assert ctypes.sizeof(_WindowArgs) == 112


class Window128:
    """Use the same projection partials and KV buffers as the separate ops."""

    def __init__(self, device):
        device = torch.device(device)
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        _, fns = hip.load(
            index,
            Path(__file__).with_name("sliding128.hip"),
            ("muse_window128", "muse_window256"),
            flags=("-ffp-contract=off",),
        )
        self.kernels = {
            128: fns["muse_window128"],
            256: fns["muse_window256"],
        }
        self.kernel = fns["muse_window128"]
        self.output = torch.empty((512, 1024), device=device, dtype=torch.bfloat16)

    def run(
        self,
        partials,
        positions,
        cosine,
        slots,
        mapping,
        k,
        v,
        lengths,
        table,
        ks,
        vs,
        eps,
        qscale,
    ):
        rows = int(partials.shape[1])
        reqs = rows // 8
        assert rows in self.kernels
        assert partials.shape == (8, rows, 2304) and partials.is_contiguous()
        assert partials.dtype == ks.dtype == vs.dtype == torch.float32
        assert positions.dtype == torch.int64 and positions.is_contiguous()
        assert slots.dtype in (torch.int32, torch.int64) and slots.is_contiguous()
        assert mapping is None or (
            mapping.dtype == torch.int64 and mapping.is_contiguous()
        )
        assert cosine is None or (
            cosine.dtype == torch.float32
            and cosine.is_contiguous()
            and cosine.shape[1] == 64
        )
        assert (
            k.dtype == v.dtype == torch.float8_e4m3fn
            and k.is_contiguous()
            and v.is_contiguous()
        )
        assert table.dtype == lengths.dtype == torch.int32 and lengths.is_contiguous()
        assert (
            lengths.numel() >= reqs and table.shape[0] >= reqs and table.stride(1) == 1
        )
        out = self.output[:rows]
        args = _WindowArgs(
            *(
                x.data_ptr() if x is not None else 0
                for x in (
                    partials,
                    positions,
                    cosine,
                    slots,
                    mapping,
                    k,
                    v,
                    lengths,
                    table,
                    ks,
                    vs,
                    out,
                )
            ),
            table.stride(0),
            int(slots.dtype == torch.int64),
            eps,
            qscale,
        )
        hip.launch_struct(
            self.kernels[rows],
            (rows, 1, 1),
            (1024, 1, 1),
            args,
            torch.cuda.current_stream(k.device).cuda_stream,
        )
        return out


@triton.jit
def _swa(
    Q,
    K,
    V,
    SEQ,
    TABLE,
    O,
    MAX,
    DEN,
    KS,
    STRIDE: tl.constexpr,
    B: tl.constexpr,
    NS: tl.constexpr,
    BM: tl.constexpr,
    P: tl.constexpr,
    ORDER: tl.constexpr,
):
    tl.static_assert(BM == 16 or BM == 32 or BM == 64)
    tile = tl.program_id(0)
    QG: tl.constexpr = 64 // BM
    if ORDER == 0:
        qblock = tile % QG
        kvhead = tile // QG % 2
        split = tile // (2 * QG) % NS
        seq = tile // (2 * QG * NS)
    elif ORDER == 1:
        qblock = tile % QG
        kvhead = tile // QG % 2
        split = tile // (2 * QG * B)
        seq = tile // (2 * QG) % B
    else:
        split = tile % NS
        seq = tile // NS % B
        qblock = tile // (NS * B) % QG
        kvhead = tile // (NS * B * QG)
    kvlen = tl.load(SEQ + seq).to(tl.int32)
    context = kvlen - 8
    qrel = qblock * (BM // 8) + tl.arange(0, BM) // 8
    head = kvhead * 8 + tl.arange(0, BM) % 8
    d = tl.arange(0, 64)
    row = (seq * 8 + qrel) * 16 + head
    q = tl.load(Q + row[:, None] * 64 + d[None, :])
    # The small SGLang kernel splits each pair of queries separately. At
    # larger batches all eight queries share the same split boundaries.
    first = qblock * (BM // 8) if B <= 8 else 0
    last = (first + BM // 8 - 1) if B <= 8 else 7
    low = tl.maximum(0, context + first - 2046)
    high = tl.maximum(0, context + last + 1)
    start = low // 64
    stop = tl.cdiv(high, 64)
    span = tl.cdiv(tl.maximum(stop - start, 0), NS)
    begin = start + split * span
    end = tl.minimum(stop, begin + span)
    scale = (0.125 * 1.4426950408889634) * tl.load(KS)
    mx = tl.full((BM,), -float("inf"), tl.float32)
    den = tl.full((BM,), 0.0, tl.float32)
    acc = tl.zeros((BM, 64), tl.float32)
    col = tl.arange(0, 64)
    for block in tl.range(begin, end, num_stages=P):
        pos = block * 64 + col
        page = tl.load(
            TABLE + seq * STRIDE + block * 4 + col // 16,
            mask=pos // 16 <= ((high - 1) // 16),
            other=0,
        )
        good = (pos >= low) & (pos < high)
        idx = page.to(tl.int64) * 2048 + (col % 16) * 128 + kvhead * 64
        addr = idx[:, None] + d[None, :]
        k = tl.load(K + addr, good[:, None], 0.0).to(tl.bfloat16)
        v = tl.load(V + addr, good[:, None], 0.0).to(tl.bfloat16)
        dot = tl.dot(q, tl.trans(k)) * scale
        gap = context + qrel[:, None] - pos[None, :]
        scores = tl.where((gap >= 0) & (gap < 2047), dot, -float("inf"))
        hi = tl.maximum(mx, tl.max(scores, 1))
        hi = tl.where(hi > -float("inf"), hi, 0.0)
        probs = tl.exp2(scores - hi[:, None])
        r = tl.exp2(mx - hi)
        den = den * r + tl.sum(probs, 1)
        acc = tl.dot(probs.to(tl.bfloat16), v, acc=acc * r[:, None])
        mx = hi
    off = row * NS + split
    tl.store(MAX + off, mx)
    tl.store(DEN + off, den)
    tl.store(O + off[:, None] * 64 + d[None, :], acc)


# Query rows, waves, stages, program order, matrix instruction width.
SWA = {
    32: (16, 4, 2, 2, 16),
    64: (16, 2, 1, 2, 16),
    128: (32, 2, 1, 1, 32),
    256: (64, 2, 3, 0, 32),
}


def sliding(q, k, v, lengths, table, ks):
    m = q.shape[0]
    b = m // 8
    ns = 16 if b <= 16 else 8
    bm, waves, stages, order, mf = SWA[m]
    shape = (m, 16, ns)
    pt = torch.empty((*shape, 64), dtype=torch.float32, device=q.device)
    mx = torch.empty(shape, dtype=torch.float32, device=q.device)
    den = torch.empty_like(mx)
    _swa[(b * 2 * ns * (64 // bm),)](
        q,
        k,
        v,
        lengths,
        table,
        pt,
        mx,
        den,
        ks,
        table.stride(0),
        b,
        ns,
        bm,
        stages,
        order,
        num_warps=waves,
        num_stages=stages,
        matrix_instr_nonkdim=mf,
    )
    return pt, mx, den


@triton.jit
def _merge_gate(P, MAX, DEN, VS, G, Y, eps, NS: tl.constexpr, BM: tl.constexpr):
    # Rows are whole 64-channel heads. The gate is flat and has no
    # affine weight. Load it and V's scale alongside the partials.
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    splits = row[:, None] * NS + tl.arange(0, NS)[None, :]
    d = tl.arange(0, 64)
    offset = row[:, None] * 64 + d[None, :]
    gate = tl.load(G + offset).to(tl.float32)
    scale = tl.load(VS)
    maximum = tl.load(MAX + splits)
    denom = tl.load(DEN + splits)
    partial = tl.load(P + splits[:, :, None] * 64 + d[None, None, :])
    hi = tl.max(tl.where(denom > 0, maximum, -float("inf")), axis=1)
    hi = tl.where(hi > -float("inf"), hi, 0.0)
    weight = tl.where(denom > 0, tl.exp2(maximum - hi[:, None]), 0.0)
    total = tl.sum(denom * weight, axis=1)
    merged = tl.sum(partial * weight[:, :, None], axis=1)
    inv = tl.where(total > 0, 1.0 / total, 0.0) * scale
    # The reference rounds the normalized attention output before RMSNorm.
    x = (merged * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 64.0 + eps)
    tl.store(Y + offset, x * rstd[:, None] * tl.sigmoid(gate))


def merge_gate(partials, v_scale, gate, eps):
    rows = gate.shape[0]
    assert rows in (32, 64, 256) and gate.is_contiguous()
    ns = partials[1].shape[2]
    # Match the reduction trees for the 16- and 8-split widths.
    bm = 1 if ns == 16 else 2
    out = torch.empty_like(gate)
    _merge_gate[(rows * 16 // bm,)](
        *partials, v_scale, gate, out, eps, ns, bm, num_warps=1
    )
    return out
