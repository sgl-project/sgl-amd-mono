# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash servers that the MI300X monokernel serving test launches:
four MI300X, TP4, the Quark MXFP4 export of the checkpoint, and DSpark with the
bundled draft at a block of 7 tokens, so a verify step has 8 rows a request and a
draft step 7.

SemiAnalysis InferenceX has no MI300X recipe of the model. This is the TP4
low-latency cell of its MI355X one (``minimaxm31flash/sglang/mi355x-fp4-mtp/agentic``)
as the recipe file has it, argument for argument and variable for variable, except
the checkpoint (SGLang serves that recipe's NVFP4 one on gfx950 only) and what names
its cluster: ``HF_HOME`` and ``PYTHONNOUSERSITE``. The benchmark's throughput runs
change the recipe when they bind it, and this file does not follow them: they
simulate a fixed acceptance length (``SGLANG_SIMULATE_ACC_LEN`` and the variables
beside it) and start without the reasoning and tool-call parsers. The serving tests
measure the real acceptance.
"""

import os

# the Quark MXFP4 export: MXFP4 routed experts next to MXFP8 attention, dense-MLP
# and shared-expert linears
MODEL = os.environ.get(
    "MINIMAX_M31_FLASH_QUARK_MODEL_PATH", "amd/MiniMax-M3.1-Flash-Quark-MXFP4"
)
# the name requests give the model (--served-model-name)
SERVED_MODEL = "MiniMaxAI/MiniMax-M3.1-Flash"
ENV = {
    "PYTHONUNBUFFERED": "1",
    "SGLANG_TIMEOUT_KEEP_ALIVE": "1800",
    "SGLANG_USE_AITER": "1",
    # every sparse layer selects its own blocks (SGLang's ROCm default shares one
    # selection across each pair of layers)
    "SGLANG_MINIMAX_M3_INDEX_TOPK_FREQ": "1",
}
# Without --enable-amd-monokernel, so a test can launch the normal path too, and
# without the running-request and decode-graph limits (``running``).
COMMON = [
    "--served-model-name",
    SERVED_MODEL,
    "--trust-remote-code",
    "--reasoning-parser",
    "minimax-m3",
    "--tool-call-parser",
    "minimax-m3",
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-dspark-block-size",
    "7",
    "--speculative-use-block-verification",
    "--cuda-graph-backend-prefill",
    "breakable",
    "--tokenizer-worker-num",
    "8",
    "--watchdog-timeout",
    "3600",
    "--enable-metrics",
    "--fp8-gemm-backend",
    "aiter",
    "--tensor-parallel-size",
    "4",
    "--chunked-prefill-size",
    "32768",
    "--mem-fraction-static",
    "0.8",
]
# a verify request's rows: the bonus token and the block's 7 draft tokens
VERIFY_ROWS = 8
# the requests whose verify step the launches run at most (four: 32 rows); a step of
# more runs SGLang's forward
COVERED = 4


def running(requests: int) -> list:
    """InferenceX's limits for ``requests`` requests at a time: twice as many may
    run, and a decode graph is captured up to that batch."""
    limit = str(2 * requests)
    return ["--max-running-requests", limit, "--cuda-graph-max-bs-decode", limit]


# InferenceX at one request at a time: verify steps of 1 and 2 requests (8 and 16
# rows), each on the launches
ARGS = [*COMMON, *running(1)]
# at two: up to 4 requests run, every width (8, 16, 24 and 32 rows)
ARGS_C2 = [*COMMON, *running(2)]
# at three, by the same rule: up to 6 run, where a verify step of 5 or 6 requests (40
# and 48 rows) is past the largest width and runs SGLang's forward
ARGS_C3 = [*COMMON, *running(3)]
