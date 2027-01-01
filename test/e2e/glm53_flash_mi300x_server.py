# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3-Flash servers that the MI300X monokernel serving test launches: four
MI300X, TP4 with expert parallel across the cards, the block-FP8 checkpoint, an FP8
KV cache, and EAGLE (the NextN draft) with one chain of 5 draft tokens, so a verify
step has 6 rows a request.

This is SemiAnalysis InferenceX's MI300X deployment of the model (its recipe
``glm5.3flash/sglang/mi300x-fp8/agentx``), argument for argument and variable for
variable, except what names its cluster: the tokenizer path and revision, and
``HF_HUB_OFFLINE``, ``TRANSFORMERS_OFFLINE`` and ``PYTHONNOUSERSITE`` (its nodes are
offline; the test launcher also retries a failed offline start online); and except
``SGLANG_OPT_FUSE_MHC_POST_PRE=0``, a switch SGLang has retired: SGLang picks the
mHC path by the GPU, and on gfx942 that is the unfused one whatever the switch said.

SGLang's cookbook gives the same deployment (GLM-5.3-Flash, "MI300X and MI325X
deployment measured with SemiAnalysis InferenceX", TP4, EP4). Where its command
differs from the one here:

- it has no ``--mamba-full-memory-ratio 0.9``, ``--mamba-radix-cache-strategy
  extra_buffer`` and ``--hybrid-cache-checkpoints-level 3``, so SGLang's own
  choices for the model stand there: by InferenceX's recipe, a KDA state pool of
  0.25 with ``extra_buffer_lazy`` and one KDA state a cached path, where level 3
  keeps one at every chunk;
- it has no ``--enable-metrics``;
- it writes ``--ep-size 4`` for ``--expert-parallel-size 4`` (one argument);
- it sets ``SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK=1`` (SGLang's default) and does
  not set ``SGLANG_GLM_NEXTN_MOE_PTPC=0`` and ``SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE=0``;
- it still sets ``SGLANG_OPT_FUSE_MHC_POST_PRE=0``, which SGLang has retired;
- its command is the one for 8 concurrent requests (``--max-running-requests 16
  --cuda-graph-max-bs-decode 16``); InferenceX's has one such pair a concurrency
  (``running``).
"""

import os

# the block-FP8 checkpoint: gfx942 has no FP4 MFMA for the Quark one's MXFP4 experts
MODEL = os.environ.get("GLM_53_FLASH_FP8_MODEL_PATH", "zai-org/GLM-5.3-Flash")
# the name requests give the model (--served-model-name)
SERVED_MODEL = "zai-org/GLM-5.3-Flash"
ENV = {
    "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
    "SGLANG_USE_AITER": "1",
    "AITER_ONLINE_TUNE": "0",
    # the image's default quantizes the all-reduce to INT8
    "ROCM_QUICK_REDUCE_QUANTIZATION": "NONE",
    "SGLANG_OPT_FUSED_KDA_VERIFY": "1",
    # gfx942 takes the portable top-k, not the CUDA-header JIT kernels
    "SGLANG_DSA_FUSE_TOPK": "0",
    "SGLANG_OPT_USE_TOPK_V2": "0",
    "SGLANG_GLM_NEXTN_MOE_PTPC": "0",
    "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE": "0",
}
# Without --enable-amd-monokernel, so a test can launch the normal path too, and
# without the running-request and decode-graph limits (``running``).
COMMON = [
    "--served-model-name",
    SERVED_MODEL,
    "--trust-remote-code",
    "--tp-size",
    "4",
    "--expert-parallel-size",
    "4",
    "--quantization",
    "fp8",
    "--context-length",
    "1048576",
    "--page-size",
    "256",
    "--mem-fraction-static",
    "0.82",
    "--chunked-prefill-size",
    "8192",
    "--max-prefill-tokens",
    "8192",
    "--prefill-decode-interval",
    "0",
    "--min-free-slots-delay",
    "1",
    "--mamba-full-memory-ratio",
    "0.9",
    "--mamba-radix-cache-strategy",
    "extra_buffer",
    "--hybrid-cache-checkpoints-level",
    "3",
    "--attention-backend",
    "dsa",
    "--dsa-prefill-backend",
    "tilelang",
    "--dsa-decode-backend",
    "tilelang",
    "--dsa-topk-backend",
    "torch",
    "--linear-attn-backend",
    "triton",
    "--linear-attn-verify-backend",
    "triton",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--moe-runner-backend",
    "aiter",
    "--cuda-graph-backend-prefill",
    "disabled",
    "--speculative-algorithm",
    "EAGLE",
    "--speculative-num-steps",
    "5",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "6",
    "--speculative-attention-mode",
    "prefill",
    "--speculative-moe-a2a-backend",
    "none",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
    "--watchdog-timeout",
    "1800",
    "--dist-timeout",
    "600",
    "--enable-metrics",
]
# a verify request's rows: --speculative-num-draft-tokens
VERIFY_ROWS = 6
# the requests whose verify step the launches run at most (two: 12 rows); a step of
# more runs SGLang's forward
COVERED = 2


def running(requests: int) -> list:
    """InferenceX's limits for ``requests`` requests at a time: twice as many may
    run, and a decode graph is captured up to that batch."""
    limit = str(2 * requests)
    return ["--max-running-requests", limit, "--cuda-graph-max-bs-decode", limit]


# InferenceX at one request at a time: every verify step is of 1 or 2 requests, and
# runs the launches
ARGS = [*COMMON, *running(1)]
# at two: up to 4 requests run, and a verify step of 3 or 4 runs SGLang's forward
ARGS_C2 = [*COMMON, *running(2)]
# the KDA state pool in bf16 (f32 without it)
BF16_STATE = ["--mamba-ssm-dtype", "bfloat16"]
