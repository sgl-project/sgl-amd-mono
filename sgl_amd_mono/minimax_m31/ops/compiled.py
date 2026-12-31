# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/common/tensor_shim.py
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/host_stream.py
"""What a kernel launch needs: the device check, pointer arguments, compile hints and the current stream."""

from importlib.util import find_spec

import torch

# kernel arguments (<= 48 bytes) preloaded into SGPRs instead of s_load'ed before the first loads
PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


def available() -> bool:
    """gfx950 with FlyDSL importable."""
    return (
        torch.cuda.is_available()
        and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
        and find_spec("flydsl") is not None
    )


def ptr_arg(t: torch.Tensor, dtype=None):
    """Wrap a torch.Tensor as an fx.Pointer (PointerJitArg) for kernel launch."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    if dtype is None:
        dtype = fx.Uint8
    if type(t).__name__ == "FakeTensor" or "fake_tensor" in type(t).__module__:
        return flyc.from_c_void_p(dtype, 0)
    return flyc.from_c_void_p(dtype, t.data_ptr())


def current_stream() -> int:
    """The current device's current stream (the capture stream inside a graph capture), as the raw handle
    ``torch.cuda.current_stream().cuda_stream``."""
    return torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())
