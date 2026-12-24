# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shape-specific launchers for n6144_k2048. The model table selects the schedule."""

import functools

import torch

from sgl_amd_mono.minimax_m31.ops.gemm.common.gemm import _DECODE_KERNEL, _Config

_N6144_K2048_128_KERNEL = "n6144_k2048_128x192"


def decode_launcher(config: _Config, a_bf16: bool):
    """The decode row whose activation stages through LDS, or None (the common decode kernel)."""
    if (
        not a_bf16
        and config.kernel == _DECODE_KERNEL
        and (config.tile_m, config.tile_n, config.waves_m, config.split_k)
        == (64, 48, 1, 1)
        and not config.la_w
        and not config.la_a
        and config.w_cm is None
    ):
        # M97-128 keeps its producer's 64-row code tile and deterministic K order.
        from .decode_astage import compile_mxfp8_gemm_n6144_k2048_astage

        return compile_mxfp8_gemm_n6144_k2048_astage()
    return None


@functools.cache
def _n6144_k2048_128_launcher():
    from .tile_128x192 import compile_mxfp8_gemm_n6144_k2048_128x192

    return compile_mxfp8_gemm_n6144_k2048_128x192()


def _launch_n6144_k2048_128(activation, activation_scale, weight, weight_scale, out):
    from sgl_amd_mono.minimax_m31.ops.common.tensor_shim import _run_compiled

    assert (
        activation.shape[1] == 2048
        and out.shape[1] == 6144
        and out.dtype == torch.bfloat16
    )
    _run_compiled(
        _n6144_k2048_128_launcher(),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        activation.shape[0],
        6144,
        torch.cuda.current_stream(),
    )


LAUNCHERS = {
    _N6144_K2048_128_KERNEL: lambda config, a, sa, w, sw, out: _launch_n6144_k2048_128(
        a, sa, w, sw, out
    ),
}
