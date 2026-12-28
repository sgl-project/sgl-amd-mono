# SPDX-License-Identifier: Apache-2.0
"""One categorical sample per request from a block of FP32 probabilities."""

import torch

from .common.launch import run_compiled
from .sampling.kernels.sample_rows import compile_sample_rows
from .sampling.top_p_constants import V


class SampleRows:
    def __init__(self, device):
        self.device = device

    def blocker(self, probs, rows, seed):
        if (
            probs.ndim != 3
            or probs.shape[2] != V
            or probs.shape[1] == 0
            or probs.dtype != torch.float32
            or not probs.is_contiguous()
        ):
            return "expected contiguous FP32 probabilities [batch, stride, vocab]"
        if (
            rows.shape != (len(probs),)
            or rows.dtype != torch.int64
            or rows.stride(0) not in (0, 1)
        ):
            return "expected one contiguous or broadcast int64 index per request"
        if seed.numel() != 1 or seed.dtype != torch.int32:
            return "expected one int32 seed"
        if not probs.is_cuda or not (seed.device == rows.device == probs.device):
            return "expected inputs on the same GPU"
        return None

    def warm_up(self):
        p = torch.ones((1, 1, V), device=self.device, dtype=torch.float32)
        self(p, p.new_zeros(1, dtype=torch.int64), p.new_zeros(1, dtype=torch.int32))

    def __call__(self, probs, rows, seed):
        reason = self.blocker(probs, rows, seed)
        if reason:
            raise ValueError(reason)
        n, stride, _ = probs.shape
        out = probs.new_empty(n, dtype=torch.int64)
        if n:
            run_compiled(
                compile_sample_rows(),
                probs.data_ptr(),
                rows.data_ptr(),
                seed.data_ptr(),
                out.data_ptr(),
                n,
                stride,
                rows.stride(0),
                torch.cuda.current_stream(probs.device),
            )
        return out


def prepare(device):
    """Prepare an indexed multinomial draw. Rows and seed can change on replay."""
    return SampleRows(device)
