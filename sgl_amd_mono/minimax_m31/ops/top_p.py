# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Support check, workspace and entry of the one-launch top-p mask."""

import functools

import torch

from .common.launch import run_compiled
from .common.warm_up import entry
from .sampling.kernels import top_p as _kernel
from .sampling.kernels import top_p_fused_temp_softmax as _fused_top_p
from .sampling.top_p_constants import SPLIT_MAX_BATCH, V, splits_for


@functools.cache
def _num_cu(index: int) -> int:
    """vLLM's ``num_compute_units``: the slice count follows it."""
    return torch.cuda.get_device_properties(index).multi_processor_count


@functools.cache
def _kernel_exe(slices: int):
    return _kernel.compile_top_p_mask(slices)


@functools.cache
def _workspace(device: torch.device) -> torch.Tensor:
    """Partials + row counters, one set per device (as vLLM's ``_TRITON_SPLIT_CACHE``: launches on one stream);
    zeroed once, every launch leaves its counters at zero."""
    words = _kernel.MAX_ROWS * (_kernel.ROW_WORDS + _kernel.CNT_WORDS)
    return torch.zeros(words, dtype=torch.int32, device=device)


def _top_p_mask(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    n = logits.shape[0]
    assert (
        logits.dtype == torch.float32
        and logits.dim() == 2
        and logits.shape[1] == V
        and logits.stride(1) == 1
    )
    if not 1 <= n <= SPLIT_MAX_BATCH:
        raise ValueError("Split top-p requires a tile of one to 64 rows")
    assert p.dtype == torch.float32 and p.shape == (n,) and p.is_contiguous()
    s = splits_for(n, V, _num_cu(logits.device.index))
    run_compiled(
        _kernel_exe(s),
        logits.data_ptr(),
        logits.stride(0),
        p.data_ptr(),
        _workspace(logits.device).data_ptr(),
        n,
        8 * s * ((n + 7) // 8),
        torch.cuda.current_stream(),
    )
    return logits


def _sizes(mode):
    """First tile size for each supported split count."""
    cu = _num_cu(torch.cuda.current_device())
    first = {}
    for n in range(1, SPLIT_MAX_BATCH + 1):
        first.setdefault(splits_for(n, V, cu), n)
    return tuple(first.values())


def _inputs(mode, n, logits, p):
    """Zero rows at p 0.95 (compile-only: nothing launches)."""
    x = torch.zeros(n, V, dtype=torch.float32, device=logits.device)
    return (x, torch.full((n,), 0.95, dtype=torch.float32, device=logits.device)), {}


top_p_mask = entry(
    "sampling/top_p_mask_f32_v200064",
    mode=lambda logits, p: (),
    sizes=_sizes,
    inputs=_inputs,
)(_top_p_mask)
top_p_mask.__doc__ = (
    """Mask one tile of FP32 logits in place, leaving rows with p >= 1 untouched."""
)


def warmup_top_p_mask(device: torch.device) -> None:
    """Compile both tile sizes before graph capture."""
    for n in _sizes(()):
        x = torch.zeros(n, V, dtype=torch.float32, device=device)
        top_p_mask(x, torch.full((n,), 0.95, dtype=torch.float32, device=device))
    torch.cuda.synchronize(device)


@functools.cache
def _fused_exe(slices: int, in_bf16: bool):
    return _fused_top_p.compile_fused_temp_top_p_softmax(slices, in_bf16=in_bf16)


@functools.cache
def _fused_workspace(device: torch.device) -> torch.Tensor:
    words = _fused_top_p.MAX_ROWS * (_fused_top_p.ROW_WORDS + _fused_top_p.CNT_WORDS)
    return torch.zeros(words, dtype=torch.int32, device=device)


def fused_temp_top_p_softmax(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    stride: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch fused temp scale + top-p nucleus filter + softmax normalization (V=200064, n<=128).
    Supports fp32 or bf16 logits [n, 200064], fp32 temperatures [bs], fp32 top_ps [bs]. Returns fp32 probs [n, 200064]."""
    n = logits.shape[0]
    assert logits.dim() == 2 and logits.shape[1] == V and logits.stride(1) == 1
    assert 1 <= n <= _fused_top_p.MAX_ROWS, n
    in_bf16 = logits.dtype == torch.bfloat16
    assert in_bf16 or logits.dtype == torch.float32, logits.dtype
    assert temperatures.dtype == torch.float32 and temperatures.is_contiguous()
    assert top_ps.dtype == torch.float32 and top_ps.is_contiguous()
    if out is None:
        out = torch.empty((n, V), dtype=torch.float32, device=logits.device)
    else:
        assert (
            out.dtype == torch.float32 and out.shape == (n, V) and out.is_contiguous()
        )
    s = 32 if n <= 8 else 16
    grid = 8 * s * ((n + 7) // 8)
    run_compiled(
        _fused_exe(s, in_bf16),
        logits.data_ptr(),
        logits.stride(0),
        out.data_ptr(),
        temperatures.data_ptr(),
        top_ps.data_ptr(),
        _fused_workspace(logits.device).data_ptr(),
        n,
        int(stride),
        grid,
        torch.cuda.current_stream(),
    )
    return out


def warmup_fused_temp_top_p_softmax(device: torch.device) -> None:
    """Compile all 4 fused variants (S in {16, 32} x dtype in {fp32, bf16}) and allocate workspace before graph capture."""
    t = torch.ones((16,), dtype=torch.float32, device=device)
    p = torch.full((16,), 0.95, dtype=torch.float32, device=device)
    for dt in (torch.float32, torch.bfloat16):
        for n in (8, 16):
            x = torch.zeros((n, V), dtype=dt, device=device)
            fused_temp_top_p_softmax(x, t[: n // 8], p[: n // 8], 8)
    torch.cuda.synchronize(device)


def prepare(device, softmax):
    """Filter temperature-scaled logits and normalize the surviving mass.

    Use FP32 thresholds. sampling/top_p_mask_v200064 checks probabilities
    against the unfused distribution at rtol=1e-5 and atol=2e-6."""
    return TopP(device, softmax)


class TopP:
    """Temperature-scaled top-p distribution for the target vocabulary."""

    def __init__(self, device, softmax):
        self.device, self.softmax = device, softmax

    def warm_up(self):
        warmup_top_p_mask(self.device)
        warmup_fused_temp_top_p_softmax(self.device)

    def blocker(self, logits, temperatures, top_ps, stride):
        if stride <= 0 or logits.shape != (temperatures.numel() * stride, V):
            return "expected one temperature per block of vocabulary rows"
        if (
            logits.stride(1) != 1
            or logits.dtype not in (torch.bfloat16, torch.float32)
            or top_ps.shape != temperatures.shape
            or any(
                t.dtype != torch.float32
                or t.device != logits.device
                or not t.is_contiguous()
                for t in (temperatures, top_ps)
            )
        ):
            return "expected contiguous FP32 top-p thresholds and temperatures"
        return None

    def __call__(self, logits, temperatures, top_ps, stride):
        if logits.shape[0] <= _fused_top_p.MAX_ROWS:
            return fused_temp_top_p_softmax(logits, temperatures, top_ps, stride)
        scaled = logits.float() / temperatures.repeat_interleave(stride)[:, None]
        thresholds = top_ps.repeat_interleave(stride)
        for tile in range(0, logits.shape[0], SPLIT_MAX_BATCH):
            part = slice(tile, tile + SPLIT_MAX_BATCH)
            top_p_mask(scaled[part], thresholds[part])
        unit = scaled.new_ones((scaled.shape[0], 1))
        return self.softmax(scaled, unit, batch_invariant=True)
