"""The Mistral Large 4 servers for the monokernel serving test: MI355X, decode steps
of up to 4 rows, at TP4 (``ARGS``) and TP8 (``TP8_ARGS``). SGLang serves the model
with sgl-project/sglang#47271, and the MXFP4 checkpoint on gfx950 with #53101."""

import os

MODEL = os.environ.get(
    "MISTRAL_LARGE4_MODEL_PATH", "amd/Mistral-Large-4-1T-A52B-Quark-MXFP4"
)
# the validated servers set no environment variable for the kernels
ENV = {}
# The flags the kernels need: bf16 activations (SGLang resolves auto to fp16 for the
# checkpoint's native config) and unrotated DSA index keys. Without
# --enable-amd-monokernel, so a test can launch the normal path too.
_KERNEL_FLAGS = [
    "--dtype",
    "bfloat16",
    "--json-model-override-args",
    '{"text_config": {"index_apply_hadamard": false}}',
    "--mem-fraction-static",
    "0.85",
]
ARGS = ["--tp-size", "4", *_KERNEL_FLAGS]
# TP8 runs the indexer without context parallelism, so the spec refuses a context
# above 262144 (mistral_large4/spec.py MAX_CONTEXT)
TP8_ARGS = ["--tp-size", "8", *_KERNEL_FLAGS, "--context-length", "262144"]
