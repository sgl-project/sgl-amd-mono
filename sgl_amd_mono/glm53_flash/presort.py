# SPDX-License-Identifier: Apache-2.0
"""Hand the wide launch's sort (``gfx950/wide/sort.py``) to the block-FP8 experts.

aiter takes a registered sort (``register_presorted_moe``) only for kernels that read
its BM = 16 aux sort, the MXFP4 ones. Its CK block-FP8 kernels run behind a plain sort,
for which it has no such API yet (ROCm/aiter#7806), so ``install`` hooks aiter's
``_moe_sorting_impl`` through SGLang's HookRegistry. Within ``injected``, the sort of the
launch's routing into the output it zeroed returns the launch's rows; any other call, or
another block size, runs the hooked sort. The choice follows from the step's shape, so
every rank makes the same one.

The launch's rows hold the pairs and weights of aiter's. The pads differ: token ``b`` of
the bucket here, (topk << 24) | M there. Both are past the step's last token, and the
kernels drop such rows."""

import contextlib
import contextvars
import functools
import inspect

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry.register",
        "HookRegistry.register(source)",
        "HookRegistry.apply_hooks",
        "HookRegistry.failed_targets",
        "HookType.AROUND",
    ),
}

_SORT = "aiter.fused_moe._moe_sorting_impl"
# its parameters (SGLANG_READS does not cover aiter)
_PARAMS = (
    "topk_ids",
    "topk_weights",
    "num_experts",
    "model_dim",
    "moebuf_dtype",
    "block_size",
    "expert_mask",
    "num_local_tokens",
    "dispatch_policy",
    "use_opus",
    "return_local_topk_ids",
    "accumulate",
    "output_aux",
    "output",
)
_CALL = contextvars.ContextVar("glm53_flash_launch_sort", default=None)


def _refusal(aux, a):
    """Why the sort called with ``a`` is not the one ``aux`` describes, or None."""
    ids, wts, out = a["topk_ids"], a["topk_weights"], a.get("output")
    if a["block_size"] != aux["block_m"]:
        return f"block size {a['block_size']}"
    if (
        ids.data_ptr() != aux["topk_ids_ptr"]
        or wts.data_ptr() != aux["topk_weights_ptr"]
        or tuple(ids.shape) != (aux["M"], aux["topk"])
        or a["num_experts"] != aux["num_experts"]
    ):
        return "another routing"
    if a["expert_mask"] is not None or a["num_local_tokens"] is not None:
        return "masked experts or rows"
    if (
        a.get("return_local_topk_ids")
        or a.get("output_aux")
        or not a.get("accumulate", True)
    ):
        return "not a plain sort with a zeroed output"
    if out is None or out.data_ptr() != aux["moe_buf_ptr"]:
        return "another output"
    return None


def _launch_sort(sort, *args, **kwargs):
    """The hook around aiter's ``sort``."""
    call = _CALL.get()
    if call is None:
        return sort(*args, **kwargs)
    aux, a = call["aux"], dict(zip(_PARAMS, args), **kwargs)
    call["why"] = _refusal(aux, a)
    if call["why"] is not None:
        return sort(*args, **kwargs)
    return (
        aux["sorted_token_ids"],
        aux["sorted_weights"],
        aux["sorted_expert_ids"],
        aux["num_valid_ids"],
        a["output"],
    )


@functools.cache
def install():
    """Hook aiter's sort, once a process, when ``wide.Wide`` is built. By then SGLang's
    MoE runners, which come with the model, have put SGLang's own wrapper there; the
    hook has to go on top of it, as it sorts steps of up to 28 rows itself. Returns why
    it could not, or None."""
    import aiter.fused_moe as fm
    from sglang.srt.plugins.hook_registry import HookRegistry, HookSource, HookType

    sort = getattr(fm, "_moe_sorting_impl", None)
    if sort is None:
        return "aiter has no _moe_sorting_impl"
    params = tuple(inspect.signature(sort).parameters)
    if params != _PARAMS:
        return f"aiter's sort takes {params}"
    source = HookSource("sgl_amd_mono", "sgl-amd-mono")
    HookRegistry.register(_SORT, _launch_sort, HookType.AROUND, source=source)
    # rebinds the name in every module that holds it, the one that calls the sort too
    HookRegistry.apply_hooks()
    failed = HookRegistry.failed_targets().get(_SORT)
    return f"no hook on aiter's sort: {failed}" if failed else None


@contextlib.contextmanager
def injected(aux):
    """Within: aiter's plain sort of ``aux``, the dict ``register_presorted_moe`` takes,
    is the launch's. Yields a dict whose "why" is None once aiter took it, else the
    reason it did not."""
    call = {"aux": aux, "why": install() or "aiter called no plain sort"}
    token = _CALL.set(call)
    try:
        yield call
    finally:
        _CALL.reset(token)
