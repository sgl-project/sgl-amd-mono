# SPDX-License-Identifier: Apache-2.0
"""Model-wide forwards on SGLang's existing megakernel lifecycle."""

from sglang.kernels.plugin_kernels.megakernel.spec import (
    KVPoolLayout,
    SupportsPrefillBody,
)
from sglang.srt.kernel_plugins.megakernel import (
    get_oot_megakernel_selection,
    load_selected_oot_megakernel,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    _resolve_transformer_layer_model,
)
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

SGLANG_REQUIRES = ("kernels/plugin_kernels/megakernel/spec.py", "KVPoolLayout")
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "KVPoolLayout",
        "SupportsPrefillBody",
    ),
    "srt/kernel_plugins/nvidia/binding.py": ("PreparationView",),
    "srt/kernel_plugins/megakernel.py": (
        "get_oot_megakernel_selection",
        "load_selected_oot_megakernel",
    ),
    "srt/model_executor/runner/prefill_cuda_graph_runner.py": (
        "_resolve_transformer_layer_model",
    ),
    "srt/runtime_context.py": ("get_exec", "get_parallel", "get_schedule"),
}


class MonoBinding:
    """Each local phase returns its value and the fields all TP ranks must agree on."""

    def select(self, args, model, hf_config, is_draft):
        selection = get_oot_megakernel_selection(args)
        spec = load_selected_oot_megakernel(args)
        sizes = spec.requires.tp_sizes
        if sizes and get_parallel().tp_size not in sizes:
            raise ValueError(f"{spec.name} requires TP in {sorted(sizes)}")
        if not is_draft:
            if selection.architecture not in hf_config.architectures:
                raise ValueError("the selected model architecture has changed")
            if spec.model_disable_reasons:
                reasons = spec.model_disable_reasons(model, hf_config)
                if reasons:
                    raise ValueError(", ".join(reasons))
        return spec, (selection, spec.name, is_draft, spec.prepare is not None)

    def build(self, spec, model, hf_config, context, is_draft):
        built = spec.build(model, hf_config, context)
        if not callable(built.plan) or not callable(built.forward):
            raise TypeError("a model forward must implement plan and forward")
        pool = getattr(built, "pool_layout", None)
        if pool is not None and (
            is_draft
            or not isinstance(pool, KVPoolLayout)
            or pool.page_size != get_schedule().page_size
        ):
            raise ValueError("incompatible model forward KV layout")
        runtime = getattr(built, "dspark_runtime", "")
        if not isinstance(runtime, str) or (is_draft and runtime):
            raise TypeError("only the target can name a DSpark runtime")
        if not is_draft:
            if spec.prefill_graph:
                if not (
                    isinstance(built, SupportsPrefillBody)
                    and callable(built.plan_body)
                    and callable(built.forward_body)
                    and callable(built.refill_prefill_graph)
                    and callable(built.linear_prefill_graph_seqs)
                    and _resolve_transformer_layer_model(model) is not model
                ):
                    raise ValueError("expected a separate prefill body")
            elif get_exec().graph.cuda_graph_config.prefill.backend in (
                "breakable",
                "full",
            ):
                raise ValueError("prefill graphs require a provider prefill body")
        return built, (
            tuple(built.widths),
            context.tokens_per_request,
            runtime,
            spec.prefill_graph,
            callable(getattr(built, "wrap_attention_backend", None)),
            (pool.page_size, pool.bytes_per_token) if pool else None,
        )

    def preparation_view(self, model_runner):
        # No hybrid-state view is needed for a regular model forward.
        from sglang.srt.kernel_plugins.nvidia.binding import PreparationView

        return PreparationView()

    def prefill_view(self):
        return None

    def forward_view(self, batch):
        return batch


BINDING = MonoBinding()
