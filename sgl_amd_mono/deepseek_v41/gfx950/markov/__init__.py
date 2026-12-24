# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft's sampled Markov block on gfx950 (``markov.hip``) in one launch: each
step's bias GEMV, scores, Gumbel-max pick and the ranks' bests swapped through peer
buffers, every rank's token alike without a collective. The sampled sequences' step logits
stay on this rank's shard, as SGLang keeps them (sglang#54707)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
DIM = 256  # the Markov rank the kernels hold in registers
MAX_SEQUENCES = 4
MAX_STEPS = 8
MAX_TP = 8
MAX_BLOCKS = 256
BLOCK_ROWS = 256
# every block's step record, 8 B each [launch parity][step][sequence][source rank][block]
EXCHANGE_BYTES = 2 * MAX_STEPS * MAX_SEQUENCES * MAX_TP * MAX_BLOCKS * 8


@functools.cache
def ops():
    """``torch.ops`` of ``markov.hip``, built at first use."""
    from sgl_amd_mono.common.hip_ext import load

    sources = {p.name: p.read_text() for p in sorted(_HERE.glob("*.hip"))}
    return load("sgl_amd_mono_dsv41_markov", sources, "gfx950")


class Exchange:
    """One TP group's exchange: every rank's buffer address (int64 on the host), the
    launch count of each block (``control``) and the last tokens. Collective: every
    rank builds it together, ``group`` the gloo group."""

    def __init__(self, group, rank: int, size: int, device: torch.device, part: int):
        from sgl_amd_mono.common.peer import PeerBuffer

        self.rank, self.size = rank, size
        self._buffer = PeerBuffer(EXCHANGE_BYTES, group, rank, size, device)
        self._buffer.bytes.zero_()
        self.peers = self._buffer.addresses.cpu()
        self.control = torch.zeros(blocks(part), dtype=torch.int32, device=device)
        self.tok = torch.zeros(MAX_SEQUENCES, dtype=torch.int64, device=device)

    def close(self) -> None:
        self._buffer.close()


def blocks(width: int) -> int:
    return -(-width // BLOCK_ROWS)
