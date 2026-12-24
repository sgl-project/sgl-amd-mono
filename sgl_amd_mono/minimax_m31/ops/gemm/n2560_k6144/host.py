# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shape-specific launchers for n2560_k6144. The model table selects the schedule."""

import functools

import torch

_RECT_N2560_K6144_KERNEL = "rect_n2560_k6144"
_PREFILL_N2560_K6144_192_KERNEL = "prefill_n2560_k6144_192x256"


@functools.cache
def _prefill_n2560_k6144_192_launcher():
    from .prefill_192x256 import compile_mxfp8_gemm_n2560_k6144_192x256

    return compile_mxfp8_gemm_n2560_k6144_192x256()


def _launch_prefill_n2560_k6144_192(
    activation, activation_scale, weight, weight_scale, out
):
    from sgl_amd_mono.minimax_m31.ops.common.tensor_shim import _run_compiled

    m, n = out.shape
    _run_compiled(
        _prefill_n2560_k6144_192_launcher(),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        m,
        n,
        0,
        ((m + 191) // 192) * (n // 256),
        torch.cuda.current_stream(),
    )


@functools.cache
def _rect_n2560_k6144_launcher():
    from .rect_128x160 import compile_mxfp8_gemm_n2560_k6144

    return compile_mxfp8_gemm_n2560_k6144()


def _launch_rect_n2560_k6144(activation, activation_scale, weight, weight_scale, out):
    from sgl_amd_mono.minimax_m31.ops.common.tensor_shim import _run_compiled

    assert activation.shape[1] == 6144 and out.shape[1] == 2560
    assert out.dtype == torch.bfloat16
    _run_compiled(
        _rect_n2560_k6144_launcher(),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        activation.shape[0],
        2560,
        torch.cuda.current_stream(),
    )


LAUNCHERS = {
    _PREFILL_N2560_K6144_192_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_prefill_n2560_k6144_192(a, sa, w, sw, out)
    ),
    _RECT_N2560_K6144_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_rect_n2560_k6144(a, sa, w, sw, out)
    ),
}
