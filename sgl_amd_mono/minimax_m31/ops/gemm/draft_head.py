# SPDX-License-Identifier: Apache-2.0
"""Host launcher, load-time MXFP8 weight packer, graph-safe workspace, and warmup for n50016_k6144."""

import torch

from ..common.launch import run_compiled
from .draft_head_constants import K, N
from .kernels.draft_head import MT_MAX, compile_mxfp8_gemm_n50016_k6144
from .kernels.draft_head_quant import K4_BLOCKS, quantize_k6144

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
