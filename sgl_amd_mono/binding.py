# SPDX-License-Identifier: Apache-2.0
"""TP4 MiniMax provider on the shared model-forward lifecycle."""

import msgspec
from sglang.kernels.plugin_kernels.megakernel.spec import (
    BuildContext,
    KVPoolLayout,
    SupportsPrefillBody,
)
from sglang.srt.kernel_plugins.megakernel.binding import stage_model_forward
from sglang.srt.kernel_plugins.megakernel.dispatch import ForwardDispatch
from sglang.srt.kernel_plugins.megakernel.lifecycle import (
    MegakernelBuild,
    PlatformBinding,
    PlatformMegakernel,
    get_megakernel_selection,
    load_selected_megakernel,
    local_phase,
)
from sglang.srt.kernel_plugins.megakernel.validation import deadline_s
from sglang.srt.runtime_context import get_device, get_exec, get_schedule

SGLANG_REQUIRES = ("kernels/plugin_kernels/megakernel/spec.py", "KVPoolLayout")
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "BuildContext",
        "SupportsPrefillBody",
        "KVPoolLayout",
    ),
    "srt/kernel_plugins/megakernel/binding.py": ("stage_model_forward",),
    "srt/kernel_plugins/megakernel/dispatch.py": ("ForwardDispatch",),
    "srt/kernel_plugins/megakernel/lifecycle.py": (
        "PlatformMegakernel",
        "MegakernelBuild",
        "PlatformBinding",
        "local_phase",
        "load_selected_megakernel",
        "get_megakernel_selection",
    ),
    "srt/kernel_plugins/megakernel/validation.py": ("deadline_s",),
    "srt/runtime_context.py": ("get_device", "get_exec", "get_schedule"),
}


def _has_body(built):
    return (
        isinstance(built, SupportsPrefillBody)
        and callable(built.plan_body)
        and callable(built.forward_body)
    )


class Installed(PlatformMegakernel):
    @property
    def draft_sampler(self):
        return getattr(self.built, "draft_sampler", None)

    def agreement(self):
        pool = self.pool_layout
        return dict(
            selection=self.selection.identity,
            execution=self.binding,
            body=_has_body(self.built),
            attention=callable(getattr(self.built, "wrap_attention_backend", None)),
            pool=None if pool is None else (pool.page_size, pool.bytes_per_token),
            runtime=getattr(self.built, "dspark_runtime", None),
        )


class Views(msgspec.Struct, frozen=True):
    draft: bool
    tokens_per_request: int

    # Ordinary model forwards read their views directly from ForwardBatch.
    def prefill_view(self):
        return None

    def forward_view(self, batch):
        return batch


class MonoBinding(PlatformBinding):
    def plan(self, runner):
        draft = runner.is_draft_worker
        model = runner.model

        def preflight():
            spec = load_selected_megakernel(runner.server_args)
            if not draft and spec.model_disable_reasons:
                reasons = spec.model_disable_reasons(
                    model, runner.model_config.hf_config
                )
                if reasons:
                    raise ValueError(", ".join(reasons))
            return spec

        spec = local_phase("preflight", preflight)

        def bind(built):
            pool = getattr(built, "pool_layout", None)
            if pool is not None and (
                draft
                or not isinstance(pool, KVPoolLayout)
                or pool.page_size != get_schedule().page_size
            ):
                raise ValueError("Invalid provider layout")
            runtime = getattr(built, "dspark_runtime", "")
            if not isinstance(runtime, str) or (draft and runtime):
                raise TypeError("only the target can name a DSpark runtime")
            if not callable(built.plan) or not callable(built.forward):
                raise TypeError("a model forward must implement plan and forward")
            return Installed(
                built=built,
                prepare=spec.prepare,
                binding=Views(draft, ctx.tokens_per_request),
                selection=get_megakernel_selection(runner.server_args),
                pool_layout=pool,
            )

        def stage(installed):
            needs_body = (
                not draft
                and get_exec().graph.cuda_graph_config.prefill.backend
                in ("full", "breakable")
            )
            return stage_model_forward(
                model,
                spec=spec,
                dispatch=ForwardDispatch(
                    built=installed.built,
                    original=model.forward,
                    binding=installed.binding,
                ),
                prefill_graph=needs_body or _has_body(installed.built),
            )

        ctx = BuildContext(
            widths=(),
            tokens_per_request=runner.decode_num_tokens_per_req(),
            deadline_s=deadline_s(get_device().watchdog_timeout),
        )
        return MegakernelBuild(spec=spec, context=ctx, bind=bind, stage_dispatch=stage)


BINDING = MonoBinding()
