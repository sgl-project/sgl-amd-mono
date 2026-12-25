# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shape-specific launchers for n6144_k8192. The model table selects the schedule."""

import functools

import torch

from sgl_amd_mono.minimax_m31.ops.gemm.common.gemm import (
    _FOURWAVE_GRID_MAX,
)

_PREFILL_N6144_K8192_192_KERNEL = "prefill_n6144_k8192_256x192"
_PREFILL_N6144_K8192_192_ONE_KERNEL = "prefill_n6144_k8192_256x192_one_tile"
_PREFILL_N6144_K8192_192_SPLIT2_KERNEL = "prefill_n6144_k8192_256x192_split2"


@functools.cache
def _prefill_n6144_k8192_192_launcher(k: int = 8192, grid_max: int = 256):
    from .prefill_256x192 import compile_mxfp8_gemm_n6144_k8192_256x192

    return compile_mxfp8_gemm_n6144_k8192_256x192(k, grid_max)


@functools.cache
def _prefill_n6144_k8192_192_one_launcher():
    from .prefill_256x192_one_tile import (
        compile_mxfp8_gemm_n6144_k8192_256x192_one_tile,
    )

    return compile_mxfp8_gemm_n6144_k8192_256x192_one_tile()


def _launch_prefill_n6144_k8192_192(
    activation, activation_scale, weight, weight_scale, out, *, one_tile=False
):
    from sgl_amd_mono.minimax_m31.ops.common.tensor_shim import _run_compiled

    m, n = out.shape
    n_work = ((m + 255) // 256) * (n // 192)
    if one_tile and n_work > 256:
        raise ValueError("one-tile prefill GEMM requires at most 256 workgroups")
    k = activation.shape[1]
    if one_tile and k != 8192:
        raise ValueError("the one-tile 256x192 GEMM is compiled for K 8192 only")
    grid_max = _FOURWAVE_GRID_MAX
    _run_compiled(
        _prefill_n6144_k8192_192_one_launcher()
        if one_tile
        else _prefill_n6144_k8192_192_launcher(k, grid_max),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        m,
        n,
        0,
        n_work,
        torch.cuda.current_stream(),
    )


@functools.cache
def _prefill_n6144_k8192_192_split2_launcher(p_steps: int = 32):
    from .prefill_256x192_split2 import (
        compile_mxfp8_gemm_n6144_k8192_256x192_split2,
    )

    return compile_mxfp8_gemm_n6144_k8192_256x192_split2(p_steps)


_SPLIT2_PARTIAL_FLOATS = 256 * 192  # one tile's fp32 partial
_SPLIT2_WORD_STRIDE = 32  # one ready word per tile, each on its own 128-byte line


_SPLIT2_WORDS: dict[tuple[torch.device, int], torch.Tensor] = {}


def _split2_ready_words(device: torch.device) -> torch.Tensor:
    """Eager calls reuse stream-local words; each captured call owns private words.

    A graph may replay on any stream, beside another graph or an eager call. Never borrow
    an eager stream's words during capture.
    """
    from .split2_ready import clear

    if torch.cuda.is_current_stream_capturing():
        words = torch.empty(256 * _SPLIT2_WORD_STRIDE, dtype=torch.int32, device=device)
        clear(words)
        return words
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    if key not in _SPLIT2_WORDS:
        words = torch.empty(256 * _SPLIT2_WORD_STRIDE, dtype=torch.int32, device=device)
        clear(words)
        _SPLIT2_WORDS[key] = words
    return _SPLIT2_WORDS[key]


def _launch_prefill_n6144_k8192_192_split2(
    activation, activation_scale, weight, weight_scale, out
):
    from sgl_amd_mono.minimax_m31.ops.common.tensor_shim import _run_compiled

    m, n = out.shape
    tiles = ((m + 255) // 256) * (n // 192)
    if 2 * tiles > 256:
        raise ValueError(
            "the split-2 prefill GEMM needs both splits of every tile in one round"
        )
    partials = torch.empty(
        (tiles, _SPLIT2_PARTIAL_FLOATS), dtype=torch.float32, device=out.device
    )
    _run_compiled(
        _prefill_n6144_k8192_192_split2_launcher(),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        m,
        n,
        0,
        2 * tiles,
        partials.view(-1),
        _split2_ready_words(out.device),
        torch.cuda.current_stream(),
    )


LAUNCHERS = {
    _PREFILL_N6144_K8192_192_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_prefill_n6144_k8192_192(a, sa, w, sw, out)
    ),
    _PREFILL_N6144_K8192_192_ONE_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_prefill_n6144_k8192_192(a, sa, w, sw, out, one_tile=True)
    ),
    _PREFILL_N6144_K8192_192_SPLIT2_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_prefill_n6144_k8192_192_split2(a, sa, w, sw, out)
    ),
}
