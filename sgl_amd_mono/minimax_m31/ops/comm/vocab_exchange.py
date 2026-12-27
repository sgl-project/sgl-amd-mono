# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""One stream per communicator; construct collectively before capture.

Two slots suffice: publishing phase c+1 follows the pull of phase c, so all
peers have read slot c before anyone reuses it at phase c+2. Every rank,
including empty receivers, participates in the peer wait.
"""

import torch
import torch.distributed as dist

from ..common.launch import run_compiled
from .kernels import vocab_exchange as kernel
from .kernels.vocab_exchange_stage_publish import compile_stage_publish
from .owner_exchange import OwnerExchange


class RowAllToAll(OwnerExchange):
    def __init__(self, rank, group, device, max_rows=2048):
        if not 0 < max_rows <= 2048:
            raise ValueError("expected 1..2048 owner rows")
        self.max_rows = max_rows
        self.slot_bytes = max_rows * 50016 * 2
        super().__init__(rank, group, device, self.slot_bytes)
        self.stages = {w: compile_stage_publish(w) for w in (64, 128, 512)}
        self.pulls = {w: kernel.compile_pull(w, out_fp32=False) for w in (32, 128)}
        self.pulls_fp32 = {w: kernel.compile_pull(w, out_fp32=True) for w in (32, 128)}

    def __call__(self, x, counts, out):
        """Exchange owner-sorted x into preallocated out, bit for bit.

        counts is CUDA int32 [4], identical on all ranks, nonnegative,
        sum(counts) == x.shape[0]; counts[rank] <= out.shape[0]. These device
        values are caller preconditions; checking them would synchronize.
        Counts may change between replays. One stream uses a communicator;
        independent streams need independent communicators. Every rank calls
        every exchange, including ranks receiving zero rows.
        """
        assert not self.closed
        assert x.device == self.counter.device == counts.device == out.device
        assert (
            x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[1] == 50016
            and x.is_contiguous()
        )
        assert x.shape[0] <= self.max_rows
        assert (
            counts.shape == (4,)
            and counts.dtype == torch.int32
            and counts.is_contiguous()
        )
        assert (
            out.dtype in (torch.bfloat16, torch.float32)
            and out.ndim == 2
            and out.shape[1] == 200064
            and out.is_contiguous()
        )
        stream = torch.cuda.current_stream(self.device)
        rows = x.shape[0]
        stage_wgs = 64 if rows <= 128 else (128 if rows <= 512 else 512)
        run_compiled(
            self.stages[stage_wgs],
            x.data_ptr(),
            self.ptrs[self.rank],
            self.counter,
            x.numel() // 2,
            self.slot_bytes,
            self.flags[self.rank],
            stream,
        )
        return self.pull(rows, counts, out)

    def slot(self):
        """This rank's send slot for a producer that writes and publishes it itself (the lm_head GEMM's publish
        epilogue, bf16_gemm_n50016_k6144(..., publish=comm.slot())): (pool address, slot bytes, device counter,
        flag address). The producer writes slot counter[0] & 1 with system-scope stores and its last workgroup
        publishes, as stage_publish does; then call pull. Graph safe: the slot is chosen on the device."""
        assert not self.closed
        return (
            self.ptrs[self.rank],
            self.slot_bytes,
            self.counter,
            self.flags[self.rank],
        )

    def pull(self, rows, counts, out):
        """The receive half of __call__, after this rank's ``rows`` owner-sorted rows were published (by
        __call__'s stage or by a producer through slot()). Same preconditions as __call__."""
        assert not self.closed
        assert (
            counts.device == out.device == self.counter.device
            and 0 <= rows <= self.max_rows
        )
        assert (
            counts.shape == (4,)
            and counts.dtype == torch.int32
            and counts.is_contiguous()
        )
        assert (
            out.dtype in (torch.bfloat16, torch.float32)
            and out.ndim == 2
            and out.shape[1] == 200064
            and out.is_contiguous()
        )
        stream = torch.cuda.current_stream(self.device)
        fp32 = out.dtype == torch.float32
        pull_wgs = 32 if rows < 256 else 128
        fn = (self.pulls_fp32 if fp32 else self.pulls)[pull_wgs]
        run_compiled(
            fn,
            out.data_ptr(),
            *self.ptrs,
            *self.flags,
            self.counter,
            counts,
            self.slot_bytes,
            self.rank,
            out.shape[0],
            stream,
        )
        return out

    def warmup(self):
        """Collective: compile all three stages and both pull grids eagerly.

        Every rank calls this before capture. The buffers are temporary; the
        communicator retains only its IPC pool, flags and device counter.
        """
        for rows in (4, 256, self.max_rows):
            rows = min(rows, self.max_rows)
            counts = [rows // 4 + int(r < rows % 4) for r in range(4)]
            x = torch.zeros(rows, 50016, dtype=torch.bfloat16, device=self.device)
            cs = torch.tensor(counts, dtype=torch.int32, device=self.device)
            out = torch.empty(
                counts[self.rank], 200064, dtype=torch.bfloat16, device=self.device
            )
            self(x, cs, out)
            out_f32 = torch.empty(
                counts[self.rank], 200064, dtype=torch.float32, device=self.device
            )
            self(x, cs, out_f32)
        torch.cuda.synchronize(self.device)


def prepare(group, device, max_rows):
    """Exchange logits and token IDs between four vocabulary owners.

    comm/all_to_all_n50016_ranks4 checks exact values in both directions,
    including reuse after graph capture."""
    if dist.get_world_size(group) != 4 or not 1 <= max_rows <= 2048:
        return "vocabulary exchange requires four peers and 1..2048 rows"
    return VerifyExchange(dist.get_rank(group), group, device, max_rows)


class VerifyExchange(RowAllToAll):
    """Move published logits to request owners, and gather their decisions."""

    def __init__(self, rank, group, device, max_rows):
        from .sampler import SamplerAllGather

        super().__init__(rank, group, device, max_rows)
        self.decisions = SamplerAllGather(rank, group, device)
        # A stable marker for asynchronous publication, not the current slot.
        self.published = (
            self.pool[: self.slot_bytes].view(torch.bfloat16).view(max_rows, -1)
        )

    def warm_up(self):
        self.warmup()
        self.decisions.warmup()

    def blocker(self, x, counts, out):
        if (
            x.ndim != 2
            or x.shape[1] != 50016
            or x.shape[0] > self.max_rows
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.device != self.device
            or counts.shape != (4,)
            or counts.dtype != torch.int32
            or counts.device != self.device
            or out.ndim != 2
            or out.shape[1] != 200064
            or out.device != self.device
        ):
            return "expected BF16 local logits, four counts and full rows on the owner"
        return None

    def publish(self, head, hidden, indices):
        head(hidden, row_indices=indices, publish=self.slot())
        return self.published[: hidden.shape[0]]

    def restore(self, indices):
        # Only the fallback needs to sync and undo the rank-major permutation.
        offset = ((int(self.counter.item()) - 1) & 1) * self.slot_bytes
        raw = self.pool[offset : offset + self.slot_bytes].view_as(
            self.pool[: self.slot_bytes]
        )
        return raw.view(torch.bfloat16).view_as(self.published).index_select(0, indices)

    def reset_after_capture(self):
        super().reset_after_capture()
        self.decisions.reset_after_capture()

    def close(self):
        self.decisions.close()
        super().close()
