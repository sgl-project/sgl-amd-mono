# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash on gfx1250 (MI455X): the single-launch decode step's spec
(RFC #43949).

The step kernel (ROCm/ATOM #4540, from karverma-amd/vllm's port, ``kernels/``) runs one
DSpark decode step of 1 .. ``config.MAX_REQUESTS`` requests as one persistent launch a TP
rank (TP4, or TP8 on one host or over two hosts of one UALink pod): Engram, the 40
layers, the LM head, sampling and verification, then a draft launch. SGLang's monokernel
contract replaces the model's forward only, so this spec serves no step yet: its forward
is SGLang's, and the spec is the point where the kernel is admitted, where its checkpoint
copies are kept at load (``ckpt``) and where it is built before SGLang sizes the KV cache.
With ``SGLANG_AMD_MONO_CHECK=1`` (check mode) ``check.py`` runs the target launch beside
SGLang's verify of each c1 step and logs the difference. Otherwise the kernel serves:
the build names ``dspark_runtime.Gfx1250DSparkRuntime``, which SGLang's DSpark worker
binds (``bind_dspark_runtime``) and asks to run each decode round; a round it refuses
runs SGLang's own.

The draft model has a spec of its own here only because SGLang refuses a registered
architecture with no spec for the device: its forward is SGLang's as well.
"""

from __future__ import annotations

import importlib.util
import logging

import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )

from sgl_amd_mono.common.hooks import check_enabled

from . import ckpt, config

logger = logging.getLogger(__name__)

WIDTHS = config.WIDTHS  # the verify rows of 1 .. config.MAX_REQUESTS requests
RUNTIME = __package__ + ".dspark_runtime:Gfx1250DSparkRuntime"
RESIDENT_BLOCKS = 256  # the launch grid: kernels/dims.CTAS, one workgroup a CU

# by file under sglang/ (``f(p)``: a parameter, ``"x"``: a literal); test_contract.py pins them
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "MONOKERNEL_API_VERSION",
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
    ),
    "srt/runtime_context.py": ("get_parallel", '"tp_rank"', '"tp_size"', '"tp_group"'),
    "srt/distributed/parallel_state.py": ("cpu_group",),
    "srt/arg_groups/fields/*.py": (
        "speculative_algorithm",
        "speculative_num_draft_tokens",
        "enable_encoder_swa_bounded_replay",
        "page_size",
        "context_length",
        "disaggregation_mode",
        "nnodes",
    ),
    "srt/environ.py": (
        "SGLANG_DSV4_KV_LAYOUT",
        "SGLANG_DSV4_COMPRESSED_KV_LAYOUT",
        "SGLANG_HIP_DSV41_INDEX_K_PAGE8",
        "envs",
        "SGLANG_SIMULATE_ACC_LEN",
        "SGLANG_SIMULATE_ACC_METHOD",
    ),
    "srt/layers/attention/dsv4/unified_kv_gate.py": ("is_unified_kv_triton",),
    "srt/models/deepseek_v4.py": ("model", "layers", "lm_head"),
    "kernels/ops/kvcache/dsv4_fp4_index_k_cache_hip.py": (
        "_store_fp4_index_k_split_kernel",
    ),
}

# the kernel's logits (its hidden states through SGLang's LM head) against SGLang's verify
NUMERICS = Numerics(NumericsKind.TOLERANCE, {"target.logits.cosine": 0.99})

REQUIRES = Requirements(
    server_args={
        # DSpark's uniform verify of the anchor and its 5 drafts
        "speculative_algorithm": frozenset({"DSPARK"}),
        "speculative_num_draft_tokens": frozenset({config.ROWS_PER_REQ}),
        # the paged SWA cache, not a request window
        "enable_encoder_swa_bounded_replay": frozenset({False}),
    },
    hf_config={"model_type": "deepseek_v41"},
    env={
        # fp8 nope and bf16 rope records, 584 B a token, in every window and compressed cache
        "SGLANG_DSV4_KV_LAYOUT": "v4",
        "SGLANG_DSV4_COMPRESSED_KV_LAYOUT": "auto",
        # not the row-group page-8 index-K layout
        "SGLANG_HIP_DSV41_INDEX_K_PAGE8": False,
    },
)


def _text_config(hf_config):
    return getattr(hf_config, "text_config", hf_config)


def sglang_writes_natural_fp4_index() -> bool:
    """Whether SGLang's FP4 index-K writer has the gfx1250 natural layout (a key's 64 bytes
    at ``slot * 64``, its 4 codes at ``slot * 4``), the layout the kernel reads. Older
    SGLang writes the split 64-key pages there."""
    from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache_hip import (
        _store_fp4_index_k_split_kernel,
    )

    return "NATURAL" in _store_fp4_index_k_split_kernel.arg_names


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    """What ``REQUIRES`` cannot state: check mode, the page size and context, the paged
    SWA cache, the checkpoint's dimensions and FlyDSL."""
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import is_unified_kv_triton

    reasons = config.config_reasons(cfg)
    if is_unified_kv_triton():
        reasons.append("needs the paged SWA cache, not unified_kv")
    if not sglang_writes_natural_fp4_index():
        reasons.append(
            "SGLang writes the FP4 index keys in split pages; the step reads the gfx1250 "
            "natural layout (one 64-byte row and 4 codes a key)"
        )
    why = config.model_refusal(_text_config(hf_config))
    if why is not None:
        reasons.append(why)
    if importlib.util.find_spec("flydsl") is None:
        reasons.append("needs FlyDSL")
    return reasons


def _experts(text) -> dict[str, int]:
    """Each layer's routed experts by checkpoint prefix: the target's, then the draft's."""
    out = {
        f"layers.{i}": int(text.n_routed_experts)
        for i in range(int(text.num_hidden_layers))
    }
    out.update(
        {
            f"mtp.{j}": int(text.dspark_n_routed_experts)
            for j in range(int(text.num_nextn_predict_layers))
        }
    )
    return out


def _load_tensor(copies: dict, model, name: str, tensor: torch.Tensor) -> None:
    """This rank's copy of each checkpoint tensor the kernel reads (``ckpt.keep``): the
    target's and, from the same checkpoint, the DSpark draft's (``mtp.*``)."""
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    device = torch.device("cuda", torch.cuda.current_device())
    ckpt.keep(
        copies,
        name,
        tensor,
        p.tp_rank,
        p.tp_size,
        device,
        _experts(_text_config(model.config)),
    )


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from .weights import Checkpoint, MonoUnsupported

    ck = Checkpoint(copies)
    reasons = []
    for prefix in _experts(_text_config(hf_config)):
        try:
            ck.experts(prefix)
        except MonoUnsupported as err:
            reasons.append(str(err))
            break
    for name in (
        "embed.weight",
        "head.weight",
        "norm.weight",
        "mtp.0.main_proj.weight",
    ):
        if not ck.has(name):
            reasons.append(f"checkpoint tensor {name} was not kept at load")
    return reasons


def check_mode() -> bool:
    """``SGLANG_AMD_MONO_CHECK=1``: SGLang's path serves every step, and the step kernel's
    target launch runs beside each one-request verify step on the same inputs and caches
    (``check.py``); otherwise the kernel serves decode rounds (``dspark_runtime.py``)."""
    return check_enabled()


def forced_acceptance_from_env() -> tuple[int, float] | None:
    """SGLang's simulated acceptance (``SGLANG_SIMULATE_ACC_LEN``, method match-expected:
    a step commits floor(L) or floor(L) + 1 tokens, the latter with probability
    L - floor(L)) as the verify stage's forced acceptance ``(nf, fr)``: nf drafts
    accepted, the next one with probability fr. None: real verification."""
    from sglang.srt.environ import envs

    length = float(envs.SGLANG_SIMULATE_ACC_LEN.get())
    if length <= 0:
        return None
    method = envs.SGLANG_SIMULATE_ACC_METHOD.get()
    if method != "match-expected":
        raise ValueError(
            f"--enable-amd-monokernel: the gfx1250 step forces acceptance as "
            f"match-expected does, not {method!r}"
        )
    length = max(1.0, min(float(config.ROWS_PER_REQ), length))
    lower = int(length)
    if lower >= config.ROWS_PER_REQ:
        return config.ROWS_PER_REQ - 1, 0.0
    return lower - 1, length - lower


class _Built:
    """The routed forward is SGLang's own; ``runner`` is the step kernel. Serving, the
    build names the DSpark runtime that runs the decode rounds (``dspark_runtime``)."""

    def __init__(self, model, runner=None, serving: bool = False) -> None:
        self.model, self.runner = model, runner
        # the step kernel's workgroups wait on each other: no kernel of another stream
        # may take a CU beside it (SGLang's ``NeedsOneStream``)
        self.needs_one_stream = True
        if serving:
            self.dspark_runtime = RUNTIME

    def forward(self, plan, *args, **kwargs):
        return type(self.model).forward(self.model, *args, **kwargs)


def _build(model, hf_config, ctx) -> _Built:
    from sglang.srt.runtime_context import get_parallel

    from . import check
    from .runner import StepRunner
    from .weights import Checkpoint, MonoUnsupported

    p = get_parallel()
    if config.TP != p.tp_size:
        # kernels/dims.py read the TP size before the TP group was published (no group: 4)
        raise ValueError(
            f"--enable-amd-monokernel: the gfx1250 step kernels were laid out for TP{config.TP} "
            f"at import, and the TP group has {p.tp_size} ranks"
        )
    text = _text_config(hf_config)
    serving = not check_mode()
    forced = forced_acceptance_from_env() if serving else None
    try:
        runner = StepRunner(
            Checkpoint(ctx.copies),
            model,
            text,
            p.tp_rank,
            p.tp_group.cpu_group,
            int(text.dspark_noise_token_id),
            forced=forced,
            serving=serving,
        )
    except MonoUnsupported as err:
        raise ValueError(
            f"--enable-amd-monokernel: the gfx1250 step kernel: {err}"
        ) from err
    # SGLang logs the copies by kind after the build: each expert stack's tensors as copies of their own
    for key in [k for k in ctx.copies if k[0] == ckpt.EXPERTS_KIND]:
        seen = set()  # (a die-local stack's scales are its weights' tensor: one copy)
        for name, t in ctx.copies.pop(key).tensors.items():
            if id(t) not in seen:
                ctx.copies[(*key, name)] = t
            seen.add(id(t))
    if serving:
        logger.info(
            "gfx1250 step: serving decode rounds of up to %d requests (forced acceptance %s)",
            runner.max_requests,
            forced,
        )
        return _Built(model, runner, serving=True)
    check.install(runner, model)
    return _Built(model, runner)


SPEC = MonoSpec(
    name="deepseek_v41_gfx1250_step",
    devices={
        "gfx1250": DeviceLimits(
            widths=WIDTHS, tp_sizes=config.TP_SIZES, resident_blocks=RESIDENT_BLOCKS
        )
    },
    # MULTI_NODE_TP: TP8 over two hosts (peer buffers over HIP fabric handles, config_reasons)
    features=frozenset({Feature.SPECULATIVE_DECODING, Feature.MULTI_NODE_TP}),
    requires=REQUIRES,
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
    load_tensor=_load_tensor,
)


def _draft_build(model, hf_config, ctx) -> _Built:
    return _Built(model)


DRAFT_SPEC = MonoSpec(
    name="deepseek_v41_gfx1250_dspark_draft",
    devices=SPEC.devices,
    features=SPEC.features,
    requires=Requirements(),
    numerics=NUMERICS,
    model_disable_reasons=lambda model, hf_config, copies: [],
    build=_draft_build,
    api_version=1,
)
