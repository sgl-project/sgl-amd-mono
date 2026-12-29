# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Gather draft IDs and verification decisions using separate IPC sequences."""

import functools

import torch

from ..common.launch import run_compiled
from .kernels.tokens import NT, compile_token_gather, slot_bytes
from .owner_exchange import OwnerExchange


@functools.cache
def _exe(decision):
    return compile_token_gather(decision)


class _TokenGather(OwnerExchange):
    decision = False

    def __init__(self, rank, group, device):
        super().__init__(rank, group, device, slot_bytes(self.decision))

    def _launch(self, x, src, src_stride, out, lengths=0, out_lengths=0, trim=0):
        assert not self.closed
        assert src.ndim == 1 and src.dtype == torch.int64 and src.is_contiguous()
        assert x.device == src.device == out.device == self.device
        assert x.dtype == out.dtype == torch.int64
        assert x.shape[0] <= NT and src.numel() <= NT and 1 <= src_stride <= NT
        run_compiled(
            _exe(self.decision),
            x.data_ptr(),
            src.data_ptr(),
            out.data_ptr(),
            lengths,
            out_lengths,
            trim,
            *self.ptrs,
            *self.flags,
            self.counter,
            x.shape[0],
            src.numel(),
            src_stride,
            x.stride(0),
            self.rank,
            torch.cuda.current_stream(self.device),
        )


class I64C7AllGather(_TokenGather):
    def __call__(self, x, src, src_stride, out):
        assert x.ndim == 2 and x.shape[1] == 7 and x.stride(1) == 1
        assert out.shape == (src.numel(), 7) and out.is_contiguous()
        self._launch(x, src, src_stride, out)
        return out

    def warmup(self):
        x = torch.zeros(1, 7, dtype=torch.int64, device=self.device)
        src = torch.tensor([self.rank], dtype=torch.int64, device=self.device)
        self(x, src, 1, torch.empty_like(x))
        torch.cuda.synchronize(self.device)


class DecisionGather(_TokenGather):
    """Exchange one bonus and accepted length per row, including empty owners."""

    decision = True

    def __call__(self, lengths, bonus, src, src_stride):
        assert lengths.device == self.device and lengths.dtype == torch.int32
        assert bonus.ndim == 1 and bonus.shape == lengths.shape
        assert lengths.is_contiguous() and bonus.is_contiguous()
        # Consumers may hold these results across the next IPC exchange.
        out_lengths = lengths.new_empty(src.numel())
        out_bonus = torch.empty_like(src)
        trim = torch.empty_like(out_lengths)
        self._launch(
            bonus,
            src,
            src_stride,
            out_bonus,
            lengths.data_ptr(),
            out_lengths.data_ptr(),
            trim.data_ptr(),
        )
        return out_lengths, out_bonus, trim

    def warmup(self):
        lengths = torch.ones(1, dtype=torch.int32, device=self.device)
        src = torch.tensor([self.rank], dtype=torch.int64, device=self.device)
        self(lengths, src, src, 1)
        torch.cuda.synchronize(self.device)
