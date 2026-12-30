# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/collectives/pull_collectives_ranks4/all_gather_fence_h6144.py
"""The sequence-parallel attention phase's unpacking all-to-all, as a per-phase-stream communicator: the packed
2048-code / 64-scale attention rows of every rank -> this rank's o_proj_full input, the scales in the GEMM's layout
(``pull_unpack_q2048_shuffled``: the release / ticket / publish in the unpack launch up to ``FENCE_MAX_TOKENS``, a
separate publication above). The payload never uses an atomic output add; only flags / tickets use atomics.
"""

import torch

from ...gfx950.stages.prefill_exchange import Collectives, Pools
from ...gfx950.stages.pull import WORLD


class FencedAllGatherComm:
    """Per-phase-stream communicator on the caller's ``Pools``, constructed before serving. Eager-only sequence
    state (the phase's ``Collectives``); no host synchronization."""

    def __init__(self, pools: Pools):
        self.p = pools

    def all_to_all_unpack_shuffled(self, coll: Collectives, packed: torch.Tensor):
        """Packed 2048-code / 64-scale attention rows ``[4 rows, 2112]`` -> o_proj_full's inputs: codes
        ``[rows, 8192]`` and shuffled E8M0 scales."""
        from ...gfx950.stages.prefill_exchange import all_to_all_unpack_q2048_shuffled

        return all_to_all_unpack_q2048_shuffled(coll, packed)

    def warm_up(self):
        """Compile both publication forms of the unpack before eager serving."""
        from ...gfx950.stages.prefill_exchange import FENCE_MAX_TOKENS

        stream = torch.cuda.current_stream(self.p.device)
        for rows in (32, FENCE_MAX_TOKENS // WORLD + 32):
            c = Collectives(self.p, 0).bind(stream)
            packed = c.alloc((WORLD * rows, 2112), torch.uint8)
            packed.zero_()
            self.all_to_all_unpack_shuffled(c, packed)
        torch.cuda.synchronize(self.p.device)
