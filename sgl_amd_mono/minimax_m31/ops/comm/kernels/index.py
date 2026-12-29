# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/split4/kernel.py
"""Flag words and device counters of the decode scorer split over four GPUs (``index_decode_score.py``; TP4, gfx950,
FlyDSL).

No tickets or atomics on a shared word: a workgroup stores its call count into its own flag word on every receiver
once its stores are released, and the waiters spin on the words they need. Call counts live on the device (one per
workgroup slot), so the handshake replays in CUDA graphs; every rank issues the same calls.
"""

WORLD = 4
SYS = 0x11  # sc0 | sc1: system-coherent
D = 128
# flag words per rank (uncached int32):
# [SC_FLAGS + p]: source p's fused scorer (index_decode_score.py);
# [SC_DONE + w]: this rank's fused-scorer workgroup w;
# [SC_IQ + p * SC_MAX_REQS + r]: source p's index-q rows of request r (fused scorer)
SC_FLAGS = 64
SC_DONE = 1024
SC_MAX_WG = 1024
SC_IQ = 2048
SC_MAX_REQS = 256
FLAG_BYTES = 12288
# device counters (int32): [CNT_SC] fused scorer calls
CNT_SC = 128
CNT_WORDS = 512
