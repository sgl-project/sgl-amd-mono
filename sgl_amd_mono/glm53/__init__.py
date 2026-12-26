# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 monokernels (RFC #43949): the spec and its SGLang glue in ``spec``, and
each ISA's kernel and host runner in its directory: ``gfx950`` (MI355X), where every
layer is a launch from the step's tokens, and ``gfx942`` (MI300X), where every layer
is a launch too, from the step's tokens or from SGLang's embedding rows, or only the
layers that reuse a top-k where a launch cannot share SGLang's index key cache
(``mixed``).

The kernel comes from ROCm/aiter#6173 at 56d6390def (Apache-2.0, Copyright (c)
2025 FlyDSL Project Contributors); each file names its origin.
"""

import importlib

from sgl_amd_mono.common.arch import GFX942

# The ISA directory this process builds from, picked once from the target: the spec
# and the check take their kernels, layouts and host runner through ``isa``
ISA = "gfx942" if GFX942 else "gfx950"


def isa(name: str):
    """This ISA's module ``name`` (``gfx950/<name>.py`` or ``gfx942/<name>.py``)."""
    return importlib.import_module(f"{__name__}.{ISA}.{name}")


# GLM-5.3's shapes, routing, rotary layout and indexer schedule, which the kernel
# builds in
HF_CONFIG = dict(
    model_type="glm_moe_dsa",
    hidden_size=6144,
    n_routed_experts=256,
    num_experts_per_tok=8,
    n_shared_experts=1,
    moe_intermediate_size=2048,
    routed_scaling_factor=2.5,
    scoring_func="sigmoid",
    n_group=1,
    topk_group=1,
    norm_topk_prob=True,
    hidden_act="silu",
    swiglu_limit=None,
    rms_norm_eps=1e-5,
    attention_bias=False,
    num_attention_heads=64,
    q_lora_rank=2048,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    rope_interleave=True,
    index_n_heads=32,
    index_head_dim=128,
    index_topk=2048,
    indexer_rope_interleave=True,
    index_topk_freq=4,
    index_skip_topk_offset=3,
)
