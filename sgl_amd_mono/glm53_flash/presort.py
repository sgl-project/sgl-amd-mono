# SPDX-License-Identifier: Apache-2.0
"""Hand aiter's 2-stage MoE the routed experts' sort that the wide launch made
(``gfx950/wide/sort.py``), for an aiter pipeline that sorts on the host.

aiter takes the launch's sort through ``aiter.presorted_moe.register_presorted_moe``
only where the selected kernels read the BM = 16 aux sort. The CK block-FP8 kernels
do not: there aiter drops the registration and sorts again, two launches a layer.
The launch's rows are that host sort too (ids (slot << 24) | token, weights, an
expert a block of 16, num_valid) and the launch zeroed the output, so
``aiter.fused_moe._moe_sorting_impl`` is wrapped (on top of SGLang's own wrapper,
as ``kimi_k31/presort.py`` wraps it) and ``injected(...)`` sets the launch's buffers
for one ``moe.experts`` call. Any mismatch (block size, shapes, an unexpected aiter
path) falls back to the wrapped sort, which is always correct. ``injected`` yields
what happened to its own call: ``used``, and ``sorts``, the (block size, reason)
of every sort aiter made inside it (reason None for the launch's)."""

import contextlib
import contextvars
import functools
import inspect

# aiter.fused_moe._moe_sorting_impl's parameters as impl() below takes them; aiter is
# not covered by SGLANG_READS, so ensure_installed() checks them and leaves the sort
# to aiter when they change.
_AITER_SORT_PARAMS = (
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
# the launch's sort is aiter's BM = 16 layout (gfx950/wide/sort.py)
BLOCK_M = 16

_INJ = contextvars.ContextVar("glm53_flash_launch_sort", default=None)
# log lines already printed: the log only, never what a call reports
_SAID: set = set()


def _say_once(msg):
    if msg in _SAID:
        return
    _SAID.add(msg)
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[glm53 wide] {msg}", flush=True)


def _mismatch(
    inj,
    topk_ids,
    topk_weights,
    num_experts,
    model_dim,
    moebuf_dtype,
    block_size,
    expert_mask,
    num_local_tokens,
    flags,
    output,
):
    """Why this sort call is not the launch's, or None when it is."""
    if int(block_size) != BLOCK_M:
        return f"block_size {int(block_size)}"
    if int(num_experts) != inj["experts"]:
        return f"experts {int(num_experts)}"
    if (
        tuple(topk_ids.shape) != (inj["m"], inj["topk"])
        or topk_ids.data_ptr() != inj["ids_ptr"]
        or topk_weights.data_ptr() != inj["wts_ptr"]
    ):
        return f"topk_ids {tuple(topk_ids.shape)} not the launch's"
    if expert_mask is not None or num_local_tokens is not None:
        return "expert_mask / num_local_tokens"
    return_local, accumulate, output_aux = flags
    if return_local or not accumulate or output_aux:
        return (
            f"return_local {return_local} accumulate {accumulate} "
            f"output_aux {output_aux}"
        )
    if (
        output is None
        or output.data_ptr() != inj["out_ptr"]
        or tuple(output.shape) != (inj["m"], int(model_dim))
        or output.dtype != moebuf_dtype
    ):
        return "output is not the launch-zeroed MoE output"
    return None


def ensure_installed():
    """Wrap aiter's sorting entry once more if something (SGLang re-applying its
    patch) replaced ours. An aiter whose entry takes other parameters is left
    unwrapped: the experts then sort as before."""
    import aiter.fused_moe as fm

    cur = fm._moe_sorting_impl
    if getattr(cur, "_glm53_flash_presort", False):
        return
    params = tuple(inspect.signature(cur).parameters)
    if params != _AITER_SORT_PARAMS:
        _say_once(f"launch sort off: aiter _moe_sorting_impl takes {params}")
        return

    @functools.wraps(cur)
    def impl(
        topk_ids,
        topk_weights,
        num_experts,
        model_dim,
        moebuf_dtype,
        block_size,
        expert_mask,
        num_local_tokens,
        dispatch_policy,
        use_opus,
        return_local_topk_ids=False,
        accumulate=True,
        output_aux=False,
        **kw,
    ):
        inj = _INJ.get()
        if inj is not None:
            out = kw.get("output")
            why = _mismatch(
                inj,
                topk_ids,
                topk_weights,
                num_experts,
                model_dim,
                moebuf_dtype,
                block_size,
                expert_mask,
                num_local_tokens,
                (return_local_topk_ids, accumulate, output_aux),
                out,
            )
            inj["sorts"].append((int(block_size), why))
            if why is None:
                inj["used"] = True
                return (
                    inj["sorted_token_ids"],
                    inj["sorted_weights"],
                    inj["sorted_expert_ids"],
                    inj["num_valid_ids"],
                    out,
                )
            _say_once(f"launch sort skipped: {why}")
        return cur(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            use_opus,
            return_local_topk_ids=return_local_topk_ids,
            accumulate=accumulate,
            output_aux=output_aux,
            **kw,
        )

    impl._glm53_flash_presort = True
    fm._moe_sorting_impl = impl
    _say_once("launch sort: aiter sorting entry wrapped")


@contextlib.contextmanager
def injected(views, ids, wts, out, experts):
    """Within: aiter's host sort of this routing (``ids``, ``wts`` [m, topk]) into the
    launch-zeroed ``out`` is the launch's ``views`` (``sort.views``). The yielded
    dict reports this call alone: ``used``, whether aiter took the launch's sort, and
    ``sorts``, one (block size, reason or None) a sort aiter made within."""
    ensure_installed()
    inj = dict(
        views,
        m=ids.shape[0],
        topk=ids.shape[1],
        experts=experts,
        ids_ptr=ids.data_ptr(),
        wts_ptr=wts.data_ptr(),
        out_ptr=out.data_ptr(),
        used=False,
        sorts=[],
    )
    tok = _INJ.set(inj)
    try:
        yield inj
    finally:
        _INJ.reset(tok)
