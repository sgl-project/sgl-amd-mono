# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""A collective load-time mapping of the four vocabulary shards; no weight copy."""

import ctypes
import functools

import torch
import torch.distributed as dist

from ..common.hip_runtime import allocation_handle, load_hip_runtime, open_mem_handle
from ..common.launch import run_compiled
from ..common.peers import exchange
from .kernels.pull import compile_fence_publish
from .kernels.vocab_gather import H, compile_vocab_gather


@functools.cache
def _kernel(dtype):
    return compile_vocab_gather(32 if dtype == torch.int32 else 64)


class VocabGather:
    """Keep the checkpoint's bf16 shard on its owner and read it directly.

    Construct once on each of four TP ranks after loading weights. Shards have
    the same vocabulary size, rank order, hidden 6144, and contiguous bf16 data.
    The weights remain alive and immutable until ``close()``. No GPU copy is
    retained. Eager and graph calls launch the same stateless FlyDSL kernel.
    """

    def __init__(self, weight, rank, group):
        assert dist.get_world_size(group) == 4
        assert (
            weight.ndim == 2
            and weight.shape[1] == H
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
        )
        if (
            torch.cuda.current_device() != weight.device.index
            or dist.get_rank(group) != rank
        ):
            raise ValueError("select this rank device before mapping weights")
        self.weight, self.rank, self.group = weight, rank, group
        self.shard_vocab = weight.shape[0]
        # A prior GPU load/preshuffle may leave dirty owner L2 lines. Publish
        # every XCD once before exposing these immutable weights to peers.
        # The arrival counter is local, only the weight allocation is exported.
        ready = torch.zeros(16, dtype=torch.int32, device=weight.device)
        run_compiled(
            compile_fence_publish(), ready.data_ptr(), 1, torch.cuda.current_stream()
        )
        base, handle = allocation_handle(weight.data_ptr())
        torch.cuda.synchronize(weight.device)
        every = exchange(
            (handle, weight.data_ptr() - base, self.shard_vocab), rank, group
        )
        if any(v[2] != self.shard_vocab for v in every):
            raise ValueError("unequal vocabulary shards")
        self.opened = {}
        pointers = []
        for r, (raw, offset, _) in enumerate(every):
            if r == rank:
                pointers.append(weight.data_ptr())
            else:
                if raw not in self.opened:
                    self.opened[raw] = open_mem_handle(raw)
                pointers.append(self.opened[raw] + offset)
        self.peers = torch.tensor(pointers, dtype=torch.int64, device=weight.device)
        torch.cuda.synchronize(weight.device)
        dist.barrier(group=group)

    def normalized(self, ids, weight, eps, projection):
        from ..mxfp8_linear import prequant_code_tile_rows
        from .vocab_norm import vocab_gather_gemma_mxfp8

        tile = prequant_code_tile_rows(ids.numel(), *projection.weight.shape)
        return vocab_gather_gemma_mxfp8(ids, self, weight, eps, tile)

    def warm_up_norm(self, weight):
        from .vocab_norm import warmup_vocab_gather_gemma_mxfp8

        warmup_vocab_gather_gemma_mxfp8(self, weight)

    def blocker(self, ids):
        if not (
            ids.ndim == 1
            and ids.is_contiguous()
            and ids.dtype in (torch.int32, torch.int64)
            and ids.device == self.weight.device
        ):
            return "expected contiguous token IDs on the embedding device"
        return None

    def __call__(self, ids):
        if reason := self.blocker(ids):
            raise ValueError(reason)
        m = ids.numel()
        out = torch.empty((m, H), dtype=torch.bfloat16, device=ids.device)
        if m:
            run_compiled(
                _kernel(ids.dtype),
                ids,
                self.peers,
                out,
                m,
                self.shard_vocab,
                torch.cuda.current_stream(),
            )
        return out

    def warm_up(self):
        for dtype in (torch.int32, torch.int64):
            self(torch.zeros(1, dtype=dtype, device=self.weight.device))

    def close(self):
        torch.cuda.synchronize(self.weight.device)
        dist.barrier(group=self.group)
        hip = load_hip_runtime()
        hip.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        for p in self.opened.values():
            rc = hip.hipIpcCloseMemHandle(ctypes.c_void_p(p))
            assert rc == 0, rc
        self.opened.clear()


def prepare(group, weight):
    """Map four BF16 embedding shards without duplicating the weights.

    Gather rows in token order without arithmetic or rounding.
    comm/vocab_gather checks exact values across shard boundaries."""
    if dist.get_world_size(group) != 4:
        return "vocabulary gather requires four peers"
    rank = dist.get_rank(group)
    descriptor = None
    if (
        weight is not None
        and weight.ndim == 2
        and weight.shape[1] == H
        and weight.is_contiguous()
        and weight.dtype == torch.bfloat16
        and weight.device.index == torch.cuda.current_device()
    ):
        descriptor = tuple(weight.shape)
    shapes = exchange(descriptor, rank, group)
    if None in shapes or len(set(shapes)) != 1:
        return "expected identical local BF16 embedding shards on all peers"
    return VocabGather(weight, rank, group)
