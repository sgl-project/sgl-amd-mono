# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 (GLM LoopLM) text config constants the kernel and its gate share."""

from sgl_amd_mono.glm53.config import HF_CONFIG

# the keys of its own bank a second-pass row attends: its newest positions
WINDOW = 128

# GLM-5.4's text config: GLM-5.3's shapes, routing and rotary layout, the loop, and, in
# place of an indexer schedule, a list of the layers that run it (``indexer_types``)
TEXT_CONFIG = {
    k: v
    for k, v in HF_CONFIG.items()
    if k not in ("model_type", "index_topk_freq", "index_skip_topk_offset")
} | dict(
    loop_prelude_layers=26,
    loop_layers=28,
    loop_cycles=2,
    loop_coda_layers=24,
    loop_swa_window=WINDOW,
)
# the layers the checkpoint holds before its NextN layer
CHECKPOINT_LAYERS = sum(
    TEXT_CONFIG[k] for k in ("loop_prelude_layers", "loop_layers", "loop_coda_layers")
)
