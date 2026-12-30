# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Launchers of the four-wave projections and the staged output decode."""

import functools

import torch

from ...gfx950.launch import run_compiled
from ...gfx950.tables import (
    _PROJECTION,
    _PROJECTION_128,
    _PROJECTION_SINGLE,
    _PROJECTION_SPLIT2,
    DECODE_KERNEL,
    FOURWAVE_GRID_MAX,
    Config,
)


@functools.cache
def _projection_128(n, k):
    from ...gfx950.stages.mxfp8_gemm import compile_tile

    return compile_tile(n, k)


def _launch_projection_128(
    config, activation, activation_scale, weight, weight_scale, out
):
    n, k = out.shape[1], activation.shape[1]
    assert out.dtype == torch.bfloat16
    run_compiled(
        _projection_128(n, k),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        activation.shape[0],
        n,
        torch.cuda.current_stream(),
    )


def _decode_output(config: Config, a_bf16: bool):
    """The decode row whose activation stages through LDS, or None (the common decode kernel)."""
    if (
        not a_bf16
        and config.kernel == DECODE_KERNEL
        and (config.tile_m, config.tile_n, config.waves_m, config.split_k)
        == (64, 48, 1, 1)
        and not config.la_w
        and not config.la_a
        and config.w_cm is None
    ):
        # M97-128 keeps its producer's 64-row code tile and deterministic K order.
        from ...gfx950.stages.mxfp8_gemm import compile_mxfp8_gemm_n6144_k2048_astage

        return compile_mxfp8_gemm_n6144_k2048_astage()
    return None


@functools.cache
def _projection(n, k, single, split_k):
    from ...gfx950.stages.mxfp8_gemm import compile_projection

    return compile_projection(n, k, FOURWAVE_GRID_MAX, single=single, split_k=split_k)


def _split_flags(device):
    # One flag per tile, spaced a cache line apart. The consumer re-arms each
    # word before that stream can submit another split projection.
    return torch.zeros(FOURWAVE_GRID_MAX * 32, dtype=torch.int32, device=device)


@functools.cache
def _stream_flags(device, stream_id):
    return _split_flags(device)


def _launch_projection(config, activation, activation_scale, weight, weight_scale, out):
    m, n = out.shape
    k = activation.shape[1]
    rows, cols = (192, 256) if n == 2560 else (256, 192)
    tiles = ((m + rows - 1) // rows) * (n // cols)
    split_k = config.kernel == _PROJECTION_SPLIT2
    single = config.kernel == _PROJECTION_SINGLE
    workgroups = tiles * (2 if split_k else 1)
    if (single or split_k) and (k != 8192 or workgroups > FOURWAVE_GRID_MAX):
        raise ValueError(
            "single-round projection requires K=8192 and at most 256 workgroups"
        )

    stream = torch.cuda.current_stream(out.device)
    scratch_addr = flag_addr = 0
    if split_k:
        # Captures can replay on any stream. Never borrow eager flags here.
        flags = (
            _split_flags(out.device)
            if torch.cuda.is_current_stream_capturing()
            else _stream_flags(out.device, stream.cuda_stream)
        )
        partials = torch.empty(
            tiles * rows * cols, dtype=torch.float32, device=out.device
        )
        # Keep both allocations alive through launch. Each pair of workgroups
        # shares one FP32 tile and one cache-line-aligned ready flag.
        scratch_addr, flag_addr = partials.data_ptr(), flags.data_ptr()

    run_compiled(
        _projection(n, k, single, split_k),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        m,
        n,
        0,
        workgroups,
        scratch_addr,
        flag_addr,
        stream,
    )


LAUNCHERS = {
    _PROJECTION_128: _launch_projection_128,
    _PROJECTION: _launch_projection,
    _PROJECTION_SINGLE: _launch_projection,
    _PROJECTION_SPLIT2: _launch_projection,
}

DECODE_OVERRIDES = {(6144, 2048): _decode_output}
