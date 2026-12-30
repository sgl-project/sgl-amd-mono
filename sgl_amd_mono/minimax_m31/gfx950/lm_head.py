# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The local vocabulary shard: BF16 weights for the target, MXFP8 for the draft."""

import functools

import torch

from .launch import run_compiled
from .stages.lm_head import (
    K4_BLOCKS,
    MT_MAX,
    compile_head,
    compile_mxfp8_gemm_n50016_k6144,
    quantize_k6144,
)
from .tables import K, N
from .warm_up import entry

# Host launcher, load-time MXFP8 weight packer, graph-safe workspace, and warmup for n50016_k6144.

MAX_M = 2048
_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def preallocate_workspace(
    max_rows: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    m16 = (max_rows + 15) // 16
    ws = _WS.get(idx)
    if ws is None or ws[0].shape[0] < max_rows or ws[1].shape[0] < m16:
        cap = max(max_rows, 1024)
        cap16 = (cap + 15) // 16
        q_buf = torch.empty((cap, K), dtype=torch.uint8, device=device)
        s_buf = torch.empty((cap16, K4_BLOCKS, 64), dtype=torch.int32, device=device)
        ws = (q_buf, s_buf)
        _WS[idx] = ws
    return ws


def pack_mxfp8_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and shuffle a [50016, 6144] bf16 lm_head shard once at load time.

    Returns (w_q_shuffled [3126, 48, 16, 128] u8, w_s [3126, 12, 64] i32).
    """
    assert w.shape == (N, K) and w.dtype == torch.bfloat16 and w.is_contiguous()
    w_q_row = torch.empty((N, K), dtype=torch.uint8, device=w.device)
    w_s = torch.empty((N // 16, K4_BLOCKS, 64), dtype=torch.int32, device=w.device)
    quantize_k6144(w, w_q_row, w_s)
    w_q = w_q_row.view(N // 16, 16, K // 128, 128).permute(0, 2, 1, 3).contiguous()
    del w_q_row
    return w_q, w_s


def _tile_cfg(m: int) -> tuple[int, int, int]:
    """Return (mt, mh, tiles) for row count m."""
    if m <= 16 * MT_MAX:
        return (m + 15) // 16, 1, 256
    tiles = 200 if m > 192 else 256
    mtiles = (m + 255) // 256
    mt = (m + mtiles * 32 - 1) // (mtiles * 32)
    return mt, 2, tiles


def mxfp8_gemm_n50016_k6144(
    x: torch.Tensor,
    w_packed: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Compute out [M, 50016] bf16 = x [M, 6144] bf16 @ W_mx^T."""
    w_q, w_s = w_packed
    m = x.shape[0]
    if m == 0:
        return out
    if m > MAX_M:
        if out is None:
            out = torch.empty((m, N), dtype=torch.bfloat16, device=x.device)
        for i in range(0, m, MAX_M):
            mxfp8_gemm_n50016_k6144(x[i : i + MAX_M], w_packed, out[i : i + MAX_M])
        return out

    m16 = (m + 15) // 16
    q_ws, s_ws = preallocate_workspace(m, x.device)
    xq = q_ws[:m]
    xs = s_ws[:m16]
    quantize_k6144(x, xq, xs)

    mt, mh, tiles = _tile_cfg(m)
    rows = 16 * mt * mh
    mtiles = (m + rows - 1) // rows
    stream = torch.cuda.current_stream(x.device)

    if out is None:
        out = torch.empty((m, N), dtype=torch.bfloat16, device=x.device)
    exe = compile_mxfp8_gemm_n50016_k6144(mt, mh, tiles)
    run_compiled(
        exe,
        xq.data_ptr(),
        xs.data_ptr(),
        w_q.data_ptr(),
        w_s.data_ptr(),
        out.data_ptr(),
        m,
        m16,
        mtiles,
        stream,
    )
    return out


def warmup_mxfp8_gemm_n50016_k6144(device: torch.device) -> None:
    """Precompile all tile variants before CUDA graph capture."""
    preallocate_workspace(1024, device)
    w_q = torch.zeros((N // 16, K // 128, 16, 128), dtype=torch.uint8, device=device)
    w_s = torch.zeros((N // 16, K4_BLOCKS, 64), dtype=torch.int32, device=device)
    # Representative M values covering every (mt, mh, tiles) bucket
    ms = (7, 28, 42, 56, 70, 84, 112, 128, 160, 192, 224, 384, 448, 512)
    for m in ms:
        x = torch.zeros((m, K), dtype=torch.bfloat16, device=device)
        mxfp8_gemm_n50016_k6144(x, (w_q, w_s))
    torch.cuda.synchronize(device)


# Host side of the lm_head shard GEMM: the load-time weight layout, the tile by M, the launch, the warm-up.


def supports(w: torch.Tensor, bias: torch.Tensor | None = None) -> bool:
    """Accept a contiguous, bias-free [50016, 6144] BF16 shard for shuffle_weight."""
    return (
        bias is None
        and tuple(w.shape) == (N, K)
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
    )


def shuffle_weight(w: torch.Tensor) -> torch.Tensor:
    """Permute into [3126, 96, 16, 64] tiles once, before graph capture."""
    assert w.shape == (N, K) and w.dtype == torch.bfloat16
    return w.view(N // 16, 16, K // 64, 64).permute(0, 2, 1, 3).contiguous().view(N, K)


def m_tile_fragments(m: int) -> int:
    """16-row fragments per wave. Keep the fewest M tiles, then balance their sizes.

    Four waves cover 1-128 rows; eight waves cover two M halves above that range.
    """
    if m <= 16 * MT_MAX:
        return (m + 15) // 16
    # Keep the fewest M tiles, then balance their fragment count. This
    # avoids padding 448/896 draft rows to 512/1024 compute rows.
    tiles = (m + 255) // 256
    return (m + tiles * 32 - 1) // (tiles * 32)


def m_halves(m: int) -> int:
    return 1 if m <= 16 * MT_MAX else 2


_kernel = functools.cache(compile_head)


def _bf16_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply by the load-time shuffled shard, accumulating in FP32.

    The caller can own the BF16 result. Safe for graph replay.
    """
    m = x.shape[0]
    assert (
        x.ndim == 2
        and x.shape[1] == K
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )
    assert w.shape == (N, K) and w.dtype == torch.bfloat16 and w.is_contiguous()
    if out is None:
        out = torch.empty(m, N, dtype=torch.bfloat16, device=x.device)
    assert out.shape == (m, N) and out.dtype == torch.bfloat16 and out.is_contiguous()
    if m > MAX_M:
        for i in range(0, m, MAX_M):
            _bf16_gemm(x[i : i + MAX_M], w, out[i : i + MAX_M])
        return out
    assert x.device == w.device == out.device
    if m:
        mt, mh = m_tile_fragments(m), m_halves(m)
        rows = 16 * mt * mh
        exe = _kernel(mt, mh, large=m > 192)
        run_compiled(
            exe,
            x.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            m,
            (m + rows - 1) // rows,
            torch.cuda.current_stream(),
        )
    return out


def _inputs(mode, n, x, w, out=None):
    """One warm-up call at ``n`` rows of zeros."""
    return (torch.zeros(n, K, dtype=torch.bfloat16, device=x.device), w), {}


# one row count per tile variant: the small tiles, the narrow and wide eight-wave tiles (m_tile_fragments, m_halves,
# large above 192 rows); every other row count up to MAX_M reuses one of these 14
WARMUP_ROWS = (
    [16 * mt for mt in range(1, MT_MAX + 1)]
    + [32 * mt for mt in range(5, MT_MAX + 1)]
    + [300, 513]
)

bf16_gemm_n50016_k6144 = entry(
    "gemm/bf16_n50016_k6144",
    mode=lambda *_, **__: None,
    sizes=lambda mode: WARMUP_ROWS,
    inputs=_inputs,
)(_bf16_gemm)


def _warm_up(w):
    """Compile using the already packed weights."""
    x = torch.zeros(max(WARMUP_ROWS), K, dtype=torch.bfloat16, device=w.device)
    for m in WARMUP_ROWS:
        bf16_gemm_n50016_k6144(x[:m], w)
    torch.cuda.synchronize(w.device)


class LanguageHead:
    """Both projections share a checkpoint. Keep their capture addresses on reload."""

    def __init__(self, weight):
        self.target = shuffle_weight(weight)
        self.draft = pack_mxfp8_weight(weight)
        preallocate_workspace(1024, weight.device)

    def reload(self, weight):
        if not supports(weight) or weight.device != self.target.device:
            raise ValueError("language head shape, dtype or device changed on reload")
        self.target.copy_(shuffle_weight(weight))
        for dst, src in zip(self.draft, pack_mxfp8_weight(weight), strict=True):
            dst.copy_(src)

    def warm_up(self):
        _warm_up(self.target)
        warmup_mxfp8_gemm_n50016_k6144(self.target.device)

    def blocker(self, x, *, out=None):
        if (
            x.ndim != 2
            or not 0 < x.shape[0] <= MAX_M
            or x.shape[1] != K
            or x.dtype != torch.bfloat16
            or x.device != self.target.device
            or not x.is_contiguous()
        ):
            return f"expected 1..{MAX_M} contiguous BF16 rows of width {K}"
        if out is not None and (
            out.dtype != torch.bfloat16
            or out.device != x.device
            or out.shape != (x.shape[0], N)
            or not out.is_contiguous()
        ):
            return f"expected contiguous BF16 output of width {N}"
        return None

    def __call__(self, x, *, out=None):
        return bf16_gemm_n50016_k6144(x, self.target, out=out)

    def project_draft(self, x):
        return mxfp8_gemm_n50016_k6144(x, self.draft)


def prepare(weight):
    """Prepare one vocabulary shard for target and draft scoring.

    The target uses BF16 weights. The draft uses E4M3 with E8M0 scales
    per 32 values. Both accumulate in FP32. gemm/bf16_n50016_k6144 and
    gemm/mxfp8_n50016_k6144 check exact results on integer products."""

    if not supports(weight) or not weight.is_cuda:
        return f"expected a contiguous BF16 head [{N},{K}] on the active device"
    return LanguageHead(weight)
