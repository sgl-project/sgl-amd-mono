"""The Kimi-K3.1 server the serving tests launch: MI35x, TP8, with DFLASH.

The checkpoint is moonshotai/Kimi-K3.1-Pro (MXFP4 experts) and the draft is
RadixArk's DFlash2 MLA draft. The recipe runs up to 4 requests a step. A verify
step of 1 request takes Kimi-K3's launches (the narrow path); a verify step of
2 to 4 requests takes the wide KDA launch.
"""

import os

MODEL = os.environ.get("KIMI_K31_MODEL_PATH", "moonshotai/Kimi-K3.1-Pro")
DRAFT = os.environ.get(
    "KIMI_K31_DFLASH_MODEL_PATH", "RadixArk/Kimi-K3.1-Dflash2-Preview"
)
ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_AITER_K3_OPT": "1",
    "AITER_FLYDSL_FORCE": "1",
    # the MXFP4 experts in aiter's gate / up interleaved layout
    "AITER_SITUV2_A8W4": "1",
}
# Without --enable-amd-monokernel, so a test can launch the normal path too.
ARGS = [
    "--trust-remote-code",
    "--tp",
    "8",
    "--kv-cache-dtype",
    "fp8_e4m3",
    # Up to 4 requests a step: the narrow launches and the wide launch's first
    # two buckets (see the module docstring).
    "--max-running-requests",
    "4",
    "--speculative-algorithm",
    "DFLASH",
    "--speculative-draft-model-path",
    DRAFT,
    "--speculative-num-draft-tokens",
    "6",
    "--speculative-draft-attention-backend",
    "triton",
    # K1 reads and writes the ReplaySSM ring
    "--enable-linear-replayssm-spec",
]
