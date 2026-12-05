# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vorapolsiloai/vllm at b55d7c2617 (Apache-2.0), which extends
# vllm-project/vllm#64534:
# vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/peer_memory.py
# ruff: noqa: E501
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.
"""Symmetric peer memory for in-kernel TP reductions."""

from __future__ import annotations

import contextlib
from typing import Self

import torch

from sgl_amd_mono.mistral_large4.gfx950.mono.common.runtime.consensus import (
    MonoUnsupported,
)
from sgl_amd_mono.mistral_large4.gfx950.mono.common.runtime.hip_ipc import (
    close_ipc_handle,
    get_allocation_base,
    get_ipc_handle,
    open_ipc_handle,
)


class SymmetricPeerBuffer:
    """Allocate one symmetric buffer and exchange its address with every rank.

    Remote HIP IPC mappings are closed by `close`. The local allocation is
    owned by `storage` and stays alive for the wrapper's lifetime.
    """

    def __init__(self, nbytes: int, rank: int = 0, npes: int = 1, group=None):
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")
        if not 0 <= rank < npes:
            raise ValueError(f"rank must be in [0, {npes}), got {rank}")
        device = None
        self.rank = rank
        self.npes = npes
        self.group = group
        self._remote_bases: list[int] = []
        self._safety_barrier_complete = False

        if npes == 1:
            device = torch.device("cuda", torch.accelerator.current_device_index())
            self.storage = torch.zeros(nbytes, dtype=torch.uint8, device=device)
            self.local_address = self.storage.data_ptr()
            addresses = [self.local_address]
        else:
            import torch.distributed as dist

            local_error = None
            mine = None
            try:
                device = torch.device("cuda", torch.accelerator.current_device_index())
                self.storage = torch.zeros(nbytes, dtype=torch.uint8, device=device)
                self.local_address = self.storage.data_ptr()
                base = get_allocation_base(self.local_address)
                mine = (get_ipc_handle(base), self.local_address - base)
            except Exception as error:  # noqa: BLE001 - reported to every rank below
                local_error = f"{type(error).__name__}: {error}"

            readiness = [None] * npes
            dist.all_gather_object(readiness, (local_error, mine), group=group)
            failed = [
                (peer, status[0])  # type: ignore[index]
                for peer, status in enumerate(readiness)
                if status[0] is not None  # type: ignore[index]
            ]
            if failed:
                detail = "; ".join(f"rank {peer}: {error}" for peer, error in failed)
                # every rank raises together, after the gather, so none is left
                # waiting in a later collective (under SGLang the spec's build
                # fails and the server does not start)
                raise MonoUnsupported(
                    f"symmetric peer allocation/export failed: {detail}"
                )

            addresses = []
            open_error = None
            for peer_rank, (_, peer) in enumerate(readiness):  # type: ignore[misc]
                handle, offset = peer  # type: ignore[has-type]
                if peer_rank == rank:
                    addresses.append(self.local_address)
                    continue
                try:
                    remote_base = open_ipc_handle(handle)
                    self._remote_bases.append(remote_base)
                    addresses.append(remote_base + offset)
                # reported to every rank below
                except Exception as error:  # noqa: BLE001
                    open_error = f"{type(error).__name__}: {error}"
                    break

            open_status = [None] * npes
            dist.all_gather_object(open_status, open_error, group=group)
            failed = [
                (peer, error)
                for peer, error in enumerate(open_status)
                if error is not None
            ]
            if failed:
                for remote_base in self._remote_bases:
                    with contextlib.suppress(Exception):  # best-effort unwind
                        close_ipc_handle(remote_base)
                self._remote_bases.clear()
                detail = "; ".join(f"rank {peer}: {error}" for peer, error in failed)
                raise MonoUnsupported(f"symmetric peer open failed: {detail}")

            dist.barrier(group=group)
        assert device is not None
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)

    def close(self) -> None:
        """Synchronize every rank, then close remote mappings.

        Every rank in the peer group must call this method in the same order.
        Repeated calls are safe. Failed closes remain tracked for a retry.
        """
        if not self._safety_barrier_complete:
            torch.accelerator.synchronize(self.storage.device)
            if self.npes > 1:
                import torch.distributed as dist

                if not dist.is_initialized():
                    raise RuntimeError(
                        "the distributed process group must remain initialized until peer buffers close"
                    )
                dist.barrier(group=self.group)
            self._safety_barrier_complete = True
        failed = []
        first_error = None
        for base in self._remote_bases:
            try:
                close_ipc_handle(base)
            # every handle is freed, then the first error raised
            except Exception as exc:  # noqa: BLE001
                failed.append(base)
                if first_error is None:
                    first_error = exc
        self._remote_bases = failed
        if first_error is not None:
            raise first_error

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
