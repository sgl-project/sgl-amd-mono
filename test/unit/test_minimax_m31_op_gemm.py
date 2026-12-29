# SPDX-License-Identifier: Apache-2.0
"""Check contracts shared by the activation producer and the MXFP8 GEMM."""

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops.gemm import mxfp8_linear as gemm
from sgl_amd_mono.minimax_m31.ops.gemm import projection


def test_deferred_qkv_never_reads_past_the_norm_tiles():
    # With speculative decoding, a rectangular decode batch can straddle
    # several producer and split-K thresholds before it reaches 1,024 rows.
    n, k = 2560, 6144
    for m in range(1, 1025):
        tile = gemm.prequant_code_tile_rows(m, n, k)
        selected = gemm._select_prequant_config(m, n, k, torch.bfloat16)
        consumer = gemm._deferred_qkv_config(m, n, k, selected)
        if not tile:
            assert consumer.kernel not in gemm._SHUFFLED_A_KERNELS
            continue
        assert consumer.tile_m % 16 == 0
        producer_rows = -(-m // tile) * tile
        consumer_rows = -(-m // consumer.tile_m) * consumer.tile_m
        assert consumer_rows <= producer_rows, (m, selected, consumer)


@pytest.mark.parametrize("n,k", [(2560, 6144), (6144, 2048), (6144, 8192)])
def test_row_major_codes_never_select_a_tiled_decode_kernel(n, k):
    for m in (1, 7, 32, 49, 64, 97, 112, 128, 384, 2048, 32768):
        cfg = gemm._select_config(m, n, k, allow_decode=False)
        assert cfg.kernel not in gemm._SHUFFLED_A_KERNELS
        if cfg.kernel not in ("aiter", "staged_ab", "4wave", "4wave_nt"):
            assert projection.LAUNCHERS.get(cfg.kernel) is not None


def test_oproj_rejects_aliased_output_before_launching():
    # The output arena and input may be views into one larger allocation.
    out = torch.empty((7, 6144), dtype=torch.bfloat16)
    x = out.view(-1)[: 7 * 2048].view(7, 2048)
    w = torch.empty((6144, 2048), dtype=torch.float8_e4m3fn, device="meta")
    scales = torch.empty((6144, 64), dtype=torch.uint8, device="meta")
    with pytest.raises(ValueError, match="overlap"):
        gemm.mxfp8_linear(x, w, scales, out=out)
