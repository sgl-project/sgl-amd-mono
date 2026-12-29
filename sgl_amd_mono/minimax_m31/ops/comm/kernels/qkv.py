# SPDX-License-Identifier: Apache-2.0
"""QKV projection of a full sequence-parallel row, written straight to the four ranks' slabs.

C[p] [M, 2560] = A [M, 6144] @ W[2560 p : 2560 (p + 1), 6144]^T for p = 0..3, in one persistent four-wave launch
(N = 10240 = 40 x 256 tiles, a multiple of both 256 and 2560). Each slab has its own pointer: this rank's is its
receive slot, a peer's is the SDMA send buffer or the IPC pool slot, so nothing is staged. Exchanging the 31.5 MB of
QKV output replaces gathering 38.9 MB of input codes. The BF16 output has the gathered path's bits."""

import functools

import torch

from ...common.launch import run_compiled
from ...gemm.kernels.four_wave import compile_mxfp8_gemm_4w

WORLD = 4
PEER_N = 2560
FULL_N = WORLD * PEER_N
QKV_K = 6144


@functools.cache
def _launcher(tiles: tuple, store_nt: bool, grid_max: int):
    return compile_mxfp8_gemm_4w(
        K=QKV_K, peer_cols=PEER_N, store_nt=store_nt, tiles=tiles, grid_max=grid_max
    )


def _plan(m: int):
    parents = ((m + 255) // 256) * (FULL_N // 256)
    r = parents % 256
    if parents > 256 and 0 < r <= 128:
        tail = (2, 2) if r <= 64 else (2, 4)
        tail_split = (256 // (64 * tail[0])) * (256 // (64 * tail[1]))
        n_tail = ((r + 7) // 8) * 8 * tail_split
        return [((4, 4), 0, parents - r), (tail, parents - r, n_tail)]
    return [((4, 4), 0, parents)]


def mxfp8_qkv_full_peer_slab(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_full: torch.Tensor,
    weight_scale_full: torch.Tensor,
    c_ptrs: list[int],
    *,
    store_nt: bool = True,
    plain_grid: bool = False,
):
    """Run [M, 6144] @ [10240, 6144]^T -> four independent [M, 2560] BF16 peer slabs at c_ptrs[0..3]."""
    m, k = activation.shape
    assert k == QKV_K and weight_full.shape == (FULL_N, QKV_K) and len(c_ptrs) == WORLD
    i8 = lambda t: t.view(torch.int8).view(-1)
    u8 = lambda t: t.view(torch.uint8).view(-1)
    stream = torch.cuda.current_stream(activation.device)
    grid_max = 32768 if plain_grid else 256
    for tiles, tile_off, n_work in _plan(m):
        run_compiled(
            _launcher(tiles, store_nt, grid_max),
            i8(activation),
            i8(weight_full),
            int(c_ptrs[0]),
            int(c_ptrs[1]),
            int(c_ptrs[2]),
            int(c_ptrs[3]),
            u8(activation_scale),
            u8(weight_scale_full),
            m,
            tile_off,
            n_work,
            stream,
        )


def warmup_qkv_peer_slab(device: torch.device):
    """Compile all 4-wave peer-slab tile variants (4x4, 2x4, 2x2) for both persistent & plain grids."""
    a = torch.zeros((256, QKV_K), dtype=torch.float8_e4m3fn, device=device)
    as_ = torch.full((256, QKV_K // 32), 127, dtype=torch.uint8, device=device)
    w = torch.zeros((FULL_N, QKV_K), dtype=torch.float8_e4m3fn, device=device)
    ws = torch.full((FULL_N, QKV_K // 32), 127, dtype=torch.uint8, device=device)
    c = torch.empty((WORLD, 256, PEER_N), dtype=torch.bfloat16, device=device)
    ptrs = [c[p].data_ptr() for p in range(WORLD)]
    i8 = lambda t: t.view(torch.int8).view(-1)
    u8 = lambda t: t.view(torch.uint8).view(-1)
    stream = torch.cuda.current_stream(device)
    for gm in (256, 32768):
        for tiles in ((4, 4), (2, 4), (2, 2)):
            run_compiled(
                _launcher(tiles, True, gm),
                i8(a),
                i8(w),
                *ptrs,
                u8(as_),
                u8(ws),
                256,
                0,
                8,
                stream,
            )
    torch.cuda.synchronize(device)
