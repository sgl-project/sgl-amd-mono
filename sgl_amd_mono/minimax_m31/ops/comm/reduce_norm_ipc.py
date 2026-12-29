# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/host.py
"""Graph-input registration, adapted from the existing norm family."""

import contextlib

import torch

from ..common.hip_runtime import allocation_handle, open_mem_handle
from ..common.peers import exchange

WORLD = 4
MAX_ENTRIES = 1 << 15


class GraphInputs:
    """IPC mapping of graph inputs, exchanged only after capture ends."""

    def __init__(self, rank, group, device):
        self.rank, self.group, self.device = rank, group, device
        self.table = torch.zeros((MAX_ENTRIES, WORLD), dtype=torch.int64, device=device)
        self._inputs: list[int] = []
        self._filled = 0
        self._opened: dict[bytes, int] = {}
        self.capturing = False

    @contextlib.contextmanager
    def capture(self):
        """Around graph capture (every rank, same captures): the fused calls
        recorded inside take table rows, filled when it exits."""
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False
            self.register_graph_buffers()

    def _row(self, x: torch.Tensor) -> int:
        n = len(self._inputs)
        if n >= MAX_ENTRIES:
            raise RuntimeError("allreduce_add_rmsnorm: address table full")
        self._inputs.append(x.data_ptr())
        return self.table.data_ptr() + n * WORLD * 8

    def register_graph_buffers(self) -> None:
        """Fill the rows taken since the last call with the 4 ranks' input
        addresses (a collective: the ranks captured the same calls in order)."""
        new = self._inputs[self._filled :]
        counts = exchange(len(new), self.rank, self.group)
        if len(set(counts)) != 1:
            raise RuntimeError(f"allreduce_add_rmsnorm: captured calls differ {counts}")
        if not new:
            return
        handles: list[bytes] = []
        index: dict[int, int] = {}
        metas = []
        for p in new:
            base, raw = allocation_handle(p)
            if base not in index:
                index[base] = len(handles)
                handles.append(raw)
            metas.append((index[base], p - base))
        every = exchange((handles, metas), self.rank, self.group)
        rows = torch.empty((len(new), WORLD), dtype=torch.int64)
        for r, (hs, ms) in enumerate(every):
            if r == self.rank:
                rows[:, r] = torch.tensor(new, dtype=torch.int64)
                continue
            bases = []
            for raw in hs:
                if raw not in self._opened:
                    self._opened[raw] = open_mem_handle(raw)
                bases.append(self._opened[raw])
            rows[:, r] = torch.tensor([bases[i] + off for i, off in ms])
        self.table[self._filled : self._filled + len(new)].copy_(rows)
        torch.cuda.synchronize(self.device)
        self._filled += len(new)
