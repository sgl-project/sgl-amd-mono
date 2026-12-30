# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/add_rmsnorm/host.py
#   amd_kernels/gemm/mxfp8_common/gemm.py
"""Dispatch of every gfx950 MXFP8 linear (``mxfp8_linear``, ``mxfp8_gemm``, ``mxfp8_gemm_shuffled``,
``mxfp8_gemm_prequant``) to its table-selected kernel, and the warm-up.

Both implementations consume the same E4M3 weights and E8M0 per-32 scales.
The AITER implementation is adapted from PR #4254 at revision 1e2e3a5 (its MXFP8 case).

``tables.py`` holds the row ranges of every shape; ``mxfp8_gemm_kernel.py`` holds the code they select.
"""

import dataclasses
import functools
import struct
from contextvars import ContextVar

import torch

from sgl_amd_mono.common.operators import Prepared

from . import add_rmsnorm_kernel
from .compiled import PRELOAD_HINTS, run_compiled
from .device import H
from .tables import (
    _PROJECTION,
    _PROJECTION_128,
    _PROJECTION_SINGLE,
    _PROJECTION_SPLIT2,
    DECODE_KERNEL,
    FOURWAVE_GRID_MAX,
    INPUTS,
    MAX_ROWS,
    ROUTES,
    SHAPES,
)
from .tables import Config as _Config
from .tables import Key, covers, lookup, warmup_rows

# Compile cache + launch wrappers of the Gemma add + RMSNorm kernels.


@functools.cache
def _add_rmsnorm_kernel():
    return add_rmsnorm_kernel.compile_add_rmsnorm()


@functools.cache
def _add_rmsnorm_mxfp8_kernel(tiled: bool):
    return add_rmsnorm_kernel.compile_add_rmsnorm_mxfp8(tiled)


def _f32_bits(v: float) -> int:
    return struct.unpack("<i", struct.pack("<f", v))[0]


def add_rmsnorm_ok(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor):
    """Shapes the FlyDSL kernels take: bf16 [m, 6144] rows with unit column stride; not under torch.compile (the
    DSpark draft): Dynamo cannot trace the launch."""
    return (
        not torch.compiler.is_compiling()
        and x.dim() == 2
        and x.shape[1] == H
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and residual.shape == x.shape
        and x.stride(1) == 1
        and residual.stride(1) == 1
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    )


def gemma_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``gemma_fused_add_rmsnorm`` (out, x + residual) bit for bit."""
    m = x.shape[0]
    out = torch.empty((m, H), dtype=x.dtype, device=x.device)
    res_out = torch.empty((m, H), dtype=x.dtype, device=x.device)
    if m:
        run_compiled(
            _add_rmsnorm_kernel(),
            x.data_ptr(),
            residual.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            res_out.data_ptr(),
            res_out.data_ptr(),  # the unused arg_aux
            m,
            x.stride(0),
            residual.stride(0),
            H,
            _f32_bits(eps),
            torch.cuda.current_stream(),
        )
    return out, res_out


def _out_or_empty(out, shape, dtype, device) -> torch.Tensor:
    if out is None:
        return torch.empty(shape, dtype=dtype, device=device)
    assert tuple(out.shape) == tuple(shape) and out.dtype == dtype
    assert out.is_contiguous()
    return out


def gemma_add_rmsnorm_mxfp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    code_tile_rows: int,
    q_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
    res_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return MXFP8 codes, shuffled E8M0 scales and the residual. A zero tile selects row-major codes."""
    assert add_rmsnorm_ok(x, residual, weight) and weight.shape == (H,)
    assert x.device == residual.device == weight.device
    m = x.shape[0]
    assert code_tile_rows >= 0 and code_tile_rows % 16 == 0
    tile = code_tile_rows or 1
    rows = (m + tile - 1) // tile * tile
    q = _out_or_empty(q_out, (rows, H), torch.float8_e4m3fn, x.device)
    scale = _out_or_empty(
        scale_out, ((rows + 31) // 32 * 32, H // 32), torch.uint8, x.device
    )
    res_out = _out_or_empty(res_out, (m, H), x.dtype, x.device)
    if m:
        run_compiled(
            _add_rmsnorm_mxfp8_kernel(code_tile_rows > 0),
            x.data_ptr(),
            residual.data_ptr(),
            weight.data_ptr(),
            q.data_ptr(),
            scale.data_ptr(),
            res_out.data_ptr(),
            res_out.data_ptr(),  # the unused arg_aux
            q.numel(),
            scale.numel(),
            m,
            x.stride(0),
            residual.stride(0),
            res_out.stride(0),
            H,
            _f32_bits(eps),
            torch.cuda.current_stream(),
        )
    return q, scale, res_out


def warmup_add_rmsnorm_mxfp8(device=None) -> None:
    """Compile the MXFP8-out add + RMSNorm on ``device``: tiled and row-major codes (no variant depends on the row
    count, the code tile or eps)."""
    device = torch.device("cuda") if device is None else torch.device(device)
    x = torch.zeros((32, H), dtype=torch.bfloat16, device=device)
    w = torch.zeros(H, dtype=torch.bfloat16, device=device)
    gemma_add_rmsnorm_mxfp8(x, x, w, 1e-6, 16)
    gemma_add_rmsnorm_mxfp8_row_major(x, x, w, 1e-6)
    torch.accelerator.synchronize()


def gemma_add_rmsnorm_mxfp8_row_major(
    x,
    residual,
    weight,
    eps,
    q_out=None,
    scale_out=None,
    res_out=None,
):
    return gemma_add_rmsnorm_mxfp8(
        x, residual, weight, eps, 0, q_out, scale_out, res_out
    )


def code_tile_rows_for(rows: int, gemm_weight: torch.Tensor) -> int:
    """The code layout the MXFP8 GEMM of ``gemm_weight`` (gemm.mxfp8_linear, preshuffled) reads at ``rows`` rows: its
    decode row's tile, or 0 for row-major codes."""

    n, k = gemm_weight.shape
    return prequant_code_tile_rows(rows, n, k, torch.bfloat16)


_warmed_for: set = set()


def warmup_for_gemm(device) -> None:
    """Compile both code layouts of ``gemma_add_rmsnorm_mxfp8_for`` on ``device`` (once per device).
    ``gemm.mxfp8_linear.warmup_mxfp8_gemm_weight`` calls it for every K 6144 weight, so the producer is warm before
    graph capture even when its first call comes later (SP prefill forwards skip it)."""
    device = torch.device(device)
    if device not in _warmed_for:
        _warmed_for.add(device)
        warmup_add_rmsnorm_mxfp8(device)


def gemma_add_rmsnorm_mxfp8_for(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gemm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The add + Gemma RMSNorm + MXFP8 quant whose codes the MXFP8 GEMM of ``gemm_weight`` reads as they are
    (``gemm.mxfp8_linear.mxfp8_gemm_prequant``): (codes, scales, x + residual), (16, 16) codes padded to its decode
    row's tile or row-major. Its first call on a device outside graph capture compiles both layouts."""
    if not torch.cuda.is_current_stream_capturing():
        warmup_for_gemm(x.device)
    tile = code_tile_rows_for(x.shape[0], gemm_weight)
    if tile:
        return gemma_add_rmsnorm_mxfp8(x, residual, weight, eps, tile)
    return gemma_add_rmsnorm_mxfp8_row_major(x, residual, weight, eps)


# Launchers of the four-wave projections and the staged output decode.


@functools.cache
def _projection_128(n, k):
    from .mxfp8_gemm_kernel import compile_tile

    return compile_tile(n, k)


def _launch_projection_128(
    config, activation, activation_scale, weight, weight_scale, out
):
    n, k = out.shape[1], activation.shape[1]
    assert out.dtype == torch.bfloat16
    run_compiled(
        _projection_128(n, k),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        activation.shape[0],
        n,
        torch.cuda.current_stream(),
    )


def _decode_output(config: _Config, a_bf16: bool):
    """The decode row whose activation stages through LDS, or None (the common decode kernel)."""
    if (
        not a_bf16
        and config.kernel == DECODE_KERNEL
        and (config.tile_m, config.tile_n, config.waves_m, config.split_k)
        == (64, 48, 1, 1)
        and not config.la_w
        and not config.la_a
        and config.w_cm is None
    ):
        # M97-128 keeps its producer's 64-row code tile and deterministic K order.
        from .mxfp8_gemm_kernel import compile_mxfp8_gemm_n6144_k2048_astage

        return compile_mxfp8_gemm_n6144_k2048_astage()
    return None


@functools.cache
def _projection(n, k, single, split_k):
    from .mxfp8_gemm_kernel import compile_projection

    return compile_projection(n, k, FOURWAVE_GRID_MAX, single=single, split_k=split_k)


def _split_flags(device):
    # One flag per tile, spaced a cache line apart. The consumer re-arms each
    # word before that stream can submit another split projection.
    return torch.zeros(FOURWAVE_GRID_MAX * 32, dtype=torch.int32, device=device)


@functools.cache
def _stream_flags(device, stream_id):
    return _split_flags(device)


def _launch_projection(config, activation, activation_scale, weight, weight_scale, out):
    m, n = out.shape
    k = activation.shape[1]
    rows, cols = (192, 256) if n == 2560 else (256, 192)
    tiles = ((m + rows - 1) // rows) * (n // cols)
    split_k = config.kernel == _PROJECTION_SPLIT2
    single = config.kernel == _PROJECTION_SINGLE
    workgroups = tiles * (2 if split_k else 1)
    if (single or split_k) and (k != 8192 or workgroups > FOURWAVE_GRID_MAX):
        raise ValueError(
            "single-round projection requires K=8192 and at most 256 workgroups"
        )

    stream = torch.cuda.current_stream(out.device)
    scratch_addr = flag_addr = 0
    if split_k:
        # Captures can replay on any stream. Never borrow eager flags here.
        flags = (
            _split_flags(out.device)
            if torch.cuda.is_current_stream_capturing()
            else _stream_flags(out.device, stream.cuda_stream)
        )
        partials = torch.empty(
            tiles * rows * cols, dtype=torch.float32, device=out.device
        )
        # Keep both allocations alive through launch. Each pair of workgroups
        # shares one FP32 tile and one cache-line-aligned ready flag.
        scratch_addr, flag_addr = partials.data_ptr(), flags.data_ptr()

    run_compiled(
        _projection(n, k, single, split_k),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        m,
        n,
        0,
        workgroups,
        scratch_addr,
        flag_addr,
        stream,
    )


LAUNCHERS = {
    _PROJECTION_128: _launch_projection_128,
    _PROJECTION: _launch_projection,
    _PROJECTION_SINGLE: _launch_projection,
    _PROJECTION_SPLIT2: _launch_projection,
}

DECODE_OVERRIDES = {(6144, 2048): _decode_output}

MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
MXFP8_SCALE_DTYPE = torch.uint8


# The decode-tier kernel (mxfp8_gemm_kernel.py) rows: tile_m = 16 * row tiles, tile_n =
# 16 * column tiles, waves_m = K-waves, split_k = K split over workgroups, waves_n =
# scheduling barriers on / off, la_w / la_a = the lookahead pair; the activation goes in
# the weight's (16, 16) layout (mxfp8_e4m3_quantize_shuffled).
_DECODE_KERNEL = DECODE_KERNEL
# the same kernel quantizing the bf16 activation itself (no quantizer launch); a
# pre-quantized activation (mxfp8_gemm) runs such a row as a plain decode row
_DECODE_FQ_KERNEL = "decode_fq"
_DECODE_KERNELS = (_DECODE_KERNEL, _DECODE_FQ_KERNEL)
# the LDS-staged kernel (mxfp8_gemm_kernel.py)
_STAGED_KERNEL = "staged_ab"
# rows whose activation is the weight's (16, 16) code layout (the decode-tier rows): only a
# producer that writes that layout (``prequant_code_tile_rows``) or a caller that quantizes
# itself (allow_decode) may select them
_SHUFFLED_A_KERNELS = _DECODE_KERNELS
# the persistent 4-wave kernel (mxfp8_gemm_kernel.py): a 256x256 tile per workgroup of 4
# waves, min(tiles, 256) workgroups; `_nt` = non-temporal output stores (the output
# larger than the 256 MB infinity cache); row-major codes, preshuffled scales, N % 256 == 0
_FOURWAVE_KERNEL = "4wave"
_FOURWAVE_NT_KERNEL = "4wave_nt"
_FOURWAVE_KERNELS = (_FOURWAVE_KERNEL, _FOURWAVE_NT_KERNEL)


def tuned_shapes(out_dtype: torch.dtype = torch.bfloat16) -> frozenset[tuple[int, int]]:
    """Only these weights may be converted to the packed MXFP8 layout."""
    if out_dtype != torch.bfloat16:
        return frozenset()
    return frozenset(shape for shape in SHAPES if covers(*shape))


# A partially installed schedule must decline at plugin resolution, before
# any in-place packing. The full coverage check also lives on each binding.
if tuned_shapes() != SHAPES:
    raise ImportError("incomplete MiniMax MXFP8 schedules")


# Graph and eager rows share the same tuple until a mode has its own tuning.
# Only query capture state for a shape whose choices actually differ.
_warmup_mode = ContextVar("minimax_m31_warmup_mode", default=None)


def _route(m: int, n: int, k: int, x: str) -> _Config:
    key = Key(n, k, x)
    eager = Key(n, k, x, mode="eager")
    if ROUTES.get(key) is not ROUTES.get(eager):
        mode = _warmup_mode.get()
        if mode == "eager" or (
            mode is None and not torch.cuda.is_current_stream_capturing()
        ):
            key = eager
    row = lookup(key, m)
    if row is None:
        raise ValueError(f"No packed MXFP8 schedule for M={m}, {key}")
    return row.config


def _select_config(
    m: int,
    n: int,
    k: int,
    out_dtype: torch.dtype = torch.bfloat16,
    allow_decode: bool = True,
) -> _Config:
    if out_dtype != torch.bfloat16:
        raise ValueError("Packed MiniMax MXFP8 requires BF16 output")
    return _route(m, n, k, "bf16" if allow_decode else "row_major")


# The first run_compiled compiles and executes; warmup must cover capture shapes.
@functools.cache
def _gemm_launcher(kernel: str, _constexprs):
    import flydsl.compiler as flyc

    if kernel == _STAGED_KERNEL:
        from .mxfp8_gemm_kernel import launch_staged_gemm

        exe, hints = flyc.jit(launch_staged_gemm.func), None
    elif kernel == "aiter":
        from .mxfp8_gemm_kernel import launch_gemm

        exe, hints = flyc.jit(launch_gemm.func), PRELOAD_HINTS
    else:
        raise ValueError(f"Unknown MXFP8 GEMM kernel: {kernel}")

    if hints is not None:
        exe.compile_hints = hints
    return exe


@functools.cache
def _fourwave_launcher(
    k: int,
    xcd_swizzle: bool,
    nt: bool,
    tiles: tuple,
    grid_max: int = 256,
):
    from .mxfp8_gemm_kernel import compile_mxfp8_gemm_4w

    return compile_mxfp8_gemm_4w(
        K=k, use_xcd_remap=xcd_swizzle, store_nt=nt, tiles=tiles, grid_max=grid_max
    )


# The persistent grid contains one workgroup per gfx950 CU.
_FOURWAVE_GRID_MAX = FOURWAVE_GRID_MAX


def _fourwave_plan(m: int, n: int, config: _Config) -> list[tuple[tuple, int, int]]:
    """The launches of a 4-wave row: (tiles, tile_off, n_work) over the 256x256 parent
    grid's index space. The row's tile runs everything; with split_k = 1 and the 256x256
    tile, a remainder of R <= 128 parent tiles (a round with idle CUs) is run instead as
    one round of sub-tiles: 128x128 for R <= 64, 128x256 for R <= 128 (measured: qkv 8192
    127 -> 109 us, 16384 205 -> 195; the 128x256 half beats 256x128 by 1-2%, a larger
    remainder is cheaper as the plain round; uniform smaller tiles for the whole GEMM
    lose, their loop pays 1.5-2x the L2 traffic per MFMA)."""
    parents = ((m + 255) // 256) * ((n + 255) // 256)
    tiles = (config.tile_m // 64, config.tile_n // 64)
    split = (256 // config.tile_m) * (256 // config.tile_n)
    r = parents % 256
    if tiles == (4, 4) and config.split_k == 1 and parents > 256 and 0 < r <= 128:
        tail = (2, 2) if r <= 64 else (2, 4)
        tail_split = (256 // (64 * tail[0])) * (256 // (64 * tail[1]))
        # the sub-tile launch deals its parents out by XCD, 8 at a time (mxfp8_gemm_4wave
        # tile_coords); the parents beyond the grid are dropped
        n_tail = (r + 7) // 8 * 8 * tail_split if config.xcd_swizzle else r * tail_split
        return [((4, 4), 0, parents - r), (tail, parents - r, n_tail)]
    if split > 1 and config.xcd_swizzle:
        parents = (parents + 7) // 8 * 8
    return [(tiles, 0, parents * split)]


def _launch_fourwave(config, activation, activation_scale, weight, weight_scale, out):
    """The persistent 4-wave kernel on the whole output (M any: rows beyond M read zero
    and their stores are dropped by the buffer bounds; N % 256 == 0 by the row check)."""

    m, k = activation.shape
    n = out.shape[1]
    i8 = lambda t: t.view(torch.int8).view(-1)  # noqa: E731
    u8 = lambda t: t.view(torch.uint8).view(-1)  # noqa: E731
    stream = torch.cuda.current_stream()
    grid_max = _FOURWAVE_GRID_MAX
    for tiles, tile_off, n_work in _fourwave_plan(m, n, config):
        run_compiled(
            _fourwave_launcher(k, config.xcd_swizzle != 0, config.kernel == _FOURWAVE_NT_KERNEL, tiles, grid_max),
            i8(activation), i8(weight), out.view(-1), u8(activation_scale), u8(weight_scale),
            m, n, tile_off, n_work, stream,
        )  # fmt: skip


def _decode_fold(config: _Config) -> int:
    """decode_fq rows with a tile of 8 / 4 rows run the folded kernel (M <= 8 / 4)."""
    if config.kernel == _DECODE_FQ_KERNEL and config.tile_m in (4, 8):
        return 16 // config.tile_m
    return 1


@functools.cache
def _decode_launcher(n, k, config: _Config, a_bf16: bool):
    override = DECODE_OVERRIDES.get((n, k))
    if override is not None:
        exe = override(config, a_bf16)
        if exe is not None:
            return exe

    from .mxfp8_gemm_kernel import compile_mxfp8_gemm_decode

    fold = _decode_fold(config) if a_bf16 else 1
    return compile_mxfp8_gemm_decode(
        N=n,
        K=k,
        RT=max(1, config.tile_m // 16),
        NI=config.tile_n // 16,
        KW=config.waves_m,
        KS=config.split_k,
        LA=(config.la_w, config.la_a)
        if config.la_w
        else None,  # 0: the deepest that fits
        sched_barriers=bool(config.waves_n),
        A_BF16=a_bf16,
        FOLD=fold,
        W_CM=config.w_cm,
    )


@functools.cache
def _dummy_i32(device):
    """Stands in for pointers a launch does not read (the staged kernel's work items and
    slabs, the activation scales of a row that quantizes the bf16 activation itself)."""
    return torch.zeros(4, dtype=torch.int32, device=device)


@functools.cache
def _reduce_launcher(_constexprs):
    import flydsl.compiler as flyc

    from .mxfp8_gemm_kernel import launch_splitk_reduce

    exe = flyc.jit(launch_splitk_reduce.func)
    exe.compile_hints = PRELOAD_HINTS
    return exe


@dataclasses.dataclass(slots=True)
class SkPartials:
    """Split-K accumulators consumed by the fused QKV epilogue."""

    tmp: torch.Tensor
    split_k: int


def preshuffle_mxfp8_weight(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from .packing import shuffle_scale_a16w4, shuffle_weight

    return (
        shuffle_weight(weight, layout=(16, 16)),
        shuffle_scale_a16w4(weight_scale, 1, False),
    )


def _weight_blocker(weight, weight_scale):
    if weight.ndim != 2 or weight.dtype != MXFP8_VALUE_DTYPE:
        return "expected a 2D E4M3 weight"
    n, k = weight.shape
    if weight_scale.shape != (n, k // 32) or weight_scale.dtype != MXFP8_SCALE_DTYPE:
        return "expected uint8 E8M0 scales [N, K/32]"
    if weight.device != weight_scale.device:
        return "weight and scales must share a device"
    if not covers(n, k):
        return f"incomplete packed MXFP8 coverage for N={n}, K={k}"
    return None


def mxfp8_e4m3_quantize_aiter(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-major E4M3 codes and E8M0 scales in AITER's shuffled layout, from the FlyDSL
    streaming kernel in ``mxfp8_gemm_kernel.py`` with the same rounding as Triton."""
    from . import mxfp8_gemm_kernel as gemm

    m, k = x.shape
    if k % 256 != 0:
        raise ValueError(f"MXFP8 quantization requires K % 256 == 0, got {k}")
    x = x.contiguous()
    quant = torch.empty((m, k), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    padded_m = (m + 31) // 32 * 32
    scale = torch.empty((padded_m, k // 32), dtype=MXFP8_SCALE_DTYPE, device=x.device)
    gemm.quantize(x, quant, scale)
    return quant, scale


def mxfp8_e4m3_quantize_shuffled(
    x: torch.Tensor, block_m: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize for the decode-tier GEMM: codes in the weight's (16, 16) preshuffled
    layout, rows padded to ``block_m`` (the padding rows get zero codes, the GEMM masks
    their outputs), scales in AITER's shuffled layout (the FlyDSL kernel)."""
    from . import mxfp8_gemm_kernel as gemm

    m, k = x.shape
    if k % 256 != 0 or block_m % 16 != 0:
        raise ValueError(
            f"needs K % 256 == 0 and 16-row tiles, got K {k}, block {block_m}"
        )
    x = x.contiguous()
    rows = (m + block_m - 1) // block_m * block_m
    quant = torch.empty((rows, k), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    scale = torch.empty(
        ((rows + 31) // 32 * 32, k // 32), dtype=MXFP8_SCALE_DTYPE, device=x.device
    )
    gemm.quantize(x, quant, scale, shuffled=True)
    return quant, scale


def _validate_oproj_output(
    out, activation, weight, weight_scale, dtype, m, n, k, activation_scale=None
):
    """Validate a caller-owned contiguous BF16 o_proj arena before any kernel writes it."""
    if (n, k) != (6144, 2048) or dtype != torch.bfloat16:
        raise ValueError("out= supports BF16 o_proj N6144 K2048")
    if (
        out.shape != (m, n)
        or out.dtype != dtype
        or out.device != activation.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out= must be contiguous [M, 6144] BF16 on the activation device"
        )
    inputs = (activation, weight, weight_scale) + (
        () if activation_scale is None else (activation_scale,)
    )
    if any(torch._C._overlaps(out, tensor) for tensor in inputs):
        raise ValueError("out= must not overlap the inputs")


def mxfp8_linear_shapes():
    """Local weights covered for every producer in eager and graph mode."""
    return tuned_shapes()


def mxfp8_linear_blocker(
    x, weight, weight_scale, out_dtype=torch.bfloat16, *, config=None, out=None
) -> str | None:
    """Check packed linear metadata. The caller owns the packing contract."""
    if config is not None:
        return "explicit schedules are for offline trials only"
    if reason := _weight_blocker(weight, weight_scale):
        return reason
    if not weight.is_contiguous() or not weight_scale.is_contiguous():
        return "packed weights and scales must be contiguous"
    return _input_blocker(x, weight, weight_scale, out_dtype, out, MAX_ROWS)


def _input_blocker(x, weight, weight_scale, out_dtype, out, max_rows):
    n, k = weight.shape
    if x.ndim != 2 or x.shape[1] != k or x.device != weight.device:
        return f"expected [M, {k}] on {weight.device}"
    if x.dtype != torch.bfloat16 or out_dtype != torch.bfloat16:
        return "expected BF16 input and output"
    if x.shape[0] > max_rows:
        return f"row count exceeds {max_rows}"
    if out is not None:
        try:
            _validate_oproj_output(
                out, x, weight, weight_scale, out_dtype, x.shape[0], n, k
            )
        except ValueError as exc:
            return str(exc)
    return None


@dataclasses.dataclass(frozen=True)
class _PreparedLinear:
    weight: torch.Tensor
    scales: torch.Tensor
    max_rows: int

    def warm_up(self):
        with torch.cuda.device(self.weight.device):
            warmup_mxfp8_gemm_weight(
                self.weight, self.scales, self.max_rows, torch.bfloat16
            )

    def blocker(self, x, *, out=None):
        if isinstance(x, tuple):
            if len(x) != 3 or out is not None:
                return "expected (codes, scales, rows) without an output arena"
            codes, scales, rows = x
            if type(rows) is not int or not 1 <= rows <= self.max_rows:
                return f"expected 1..{self.max_rows} prequantized rows"
            n, k = self.weight.shape
            tile = prequant_code_tile_rows(rows, n, k)
            padded = -(-rows // tile) * tile if tile else rows
            if (
                codes.shape != (padded, k)
                or codes.dtype not in (torch.float8_e4m3fn, torch.uint8)
                or scales.shape != (-(-padded // 32) * 32, k // 32)
                or scales.dtype != torch.uint8
                or not codes.is_contiguous()
                or not scales.is_contiguous()
                or codes.device != self.weight.device
                or scales.device != self.weight.device
            ):
                return "MXFP8 codes or E8M0 scales do not match the selected layout"
            return None
        return _input_blocker(
            x, self.weight, self.scales, torch.bfloat16, out, self.max_rows
        )

    def add_norm(self, x, residual, weight, eps):

        if not add_rmsnorm_ok(x, residual, weight):
            return None
        return gemma_add_rmsnorm_mxfp8_for(x, residual, weight, eps, self.weight)

    def row_major(self, codes, scales):
        """An upstream producer has already encoded rows in the plain input layout."""
        return mxfp8_gemm(
            codes,
            scales,
            self.weight,
            self.scales,
            torch.bfloat16,
        )

    def __call__(self, x, *, out=None):
        if reason := self.blocker(x, out=out):
            raise ValueError(reason)
        if isinstance(x, tuple):
            codes, scales, rows = x
            return mxfp8_gemm_prequant(
                codes, scales, self.weight, self.scales, torch.bfloat16, rows
            )
        return mxfp8_linear(x, self.weight, self.scales, out=out)


def mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    config: _Config | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x @ W^T`` for a BF16 activation and a preshuffled MXFP8 weight: the
    activation quantizer is the one the table's kernel wants (the decode kernel reads
    the codes in the weight's (16, 16) layout, the others row-major). ``config``: run
    this configuration instead of the table's (tests, benchmarks). ``out`` may supply a
    contiguous BF16 o_proj arena (N6144 K2048);
    the returned tensor is that same object. No output copy is made.
    """
    m, k = x.shape
    n = weight.shape[0]
    if m == 0:
        return (
            torch.empty((0, n), dtype=out_dtype, device=x.device)
            if out is None
            else out
        )
    # The GEMM validates the prepared activation below. Preserve the original-input
    # alias check here as well, without repeating all output checks on that path.
    if out is not None and torch._C._overlaps(out, x):
        raise ValueError("out= must not overlap the inputs")
    if config is None:
        config = _select_config(m, n, k, out_dtype)
    if config.kernel == _DECODE_FQ_KERNEL:
        if out is not None:
            _validate_oproj_output(out, x, weight, weight_scale, out_dtype, m, n, k)
        out = (
            torch.empty((m, n), dtype=out_dtype, device=x.device)
            if out is None
            else out
        )
        _launch_decode(
            config,
            x.contiguous(),
            _dummy_i32(x.device),
            weight,
            weight_scale,
            out,
            True,
        )
        return out
    if config.kernel == _DECODE_KERNEL:
        if out is not None:
            _validate_oproj_output(out, x, weight, weight_scale, out_dtype, m, n, k)
        activation, activation_scale = mxfp8_e4m3_quantize_shuffled(x, config.tile_m)
        out = (
            torch.empty((m, n), dtype=out_dtype, device=x.device)
            if out is None
            else out
        )
        _launch_decode(config, activation, activation_scale, weight, weight_scale, out)
        return out
    activation, activation_scale = mxfp8_e4m3_quantize_aiter(x)
    return mxfp8_gemm(
        activation, activation_scale, weight, weight_scale, out_dtype,
        config=config, out=out,
    )  # fmt: skip


def mxfp8_gemm(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    config: _Config | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply row-major E4M3 codes by the packed weight transpose.

    Both producers supply shuffled E8M0 scales. Only the activation codes
    are row-major. The decode tiles read shuffled codes instead.
    """
    m, k = activation.shape
    n = weight.shape[0]
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported output dtype: {out_dtype}")
    if out is not None:
        _validate_oproj_output(
            out, activation, weight, weight_scale, out_dtype, m, n, k, activation_scale
        )
    if config is None:
        config = _select_config(m, n, k, out_dtype, allow_decode=False)
    if config.kernel in _SHUFFLED_A_KERNELS:
        raise ValueError(
            f"{config.kernel} rows read (16, 16) codes, not row-major ones"
        )
    out = (
        torch.empty((m, n), dtype=out_dtype, device=activation.device)
        if out is None
        else out
    )
    launch = LAUNCHERS.get(config.kernel)
    if launch is not None:
        launch(config, activation, activation_scale, weight, weight_scale, out)
        return out
    if config.kernel in _FOURWAVE_KERNELS:
        _launch_fourwave(
            config, activation, activation_scale, weight, weight_scale, out
        )
        return out
    if n % config.tile_n:
        raise ValueError(f"MXFP8 GEMM tile_n {config.tile_n} does not divide N {n}")
    _launch_tiled(config, activation, activation_scale, weight, weight_scale, out)
    return out


def _select_prequant_config(m: int, n: int, k: int, out_dtype: torch.dtype) -> _Config:
    if out_dtype != torch.bfloat16:
        raise ValueError("Prequantized MiniMax MXFP8 requires BF16 output")
    return _route(m, n, k, "prequant")


def _deferred_qkv_config(m: int, n: int, k: int, config: _Config) -> _Config:
    if (n, k) != (2560, 6144):
        return config
    return _route(m, n, k, "deferred")


def prequant_code_tile_rows(
    m: int, n: int, k: int, out_dtype: torch.dtype = torch.bfloat16
) -> int:
    """For a producer of pre-quantized activations (the fused norm + quant): 0 when the
    table's row for this call reads row-major codes, else the row tile (a multiple of 16)
    of its decode row. The producer then writes the codes in the weight's (16, 16)
    layout, rows padded to the tile, and calls ``mxfp8_gemm_shuffled``: the decode row
    without the host-side shuffle ``mxfp8_gemm`` would need."""
    if not m or k % 256 or out_dtype != torch.bfloat16:
        return 0
    config = _select_prequant_config(m, n, k, out_dtype)
    if config.kernel not in _SHUFFLED_A_KERNELS:
        return 0
    return max(16, config.tile_m)  # a folded fused row: the plain kernel, 16-row tile


def prequant_buffers(
    m: int, n: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Uninitialized (codes uint8, e8m0 scales, tile) for a producer that writes this GEMM's
    pre-quantized input of ``m`` rows: codes in ``prequant_code_tile_rows``' layout, rows
    padded to the tile (tile 0: row-major), scales in AITER's layout. The GEMM masks the
    padding rows' outputs."""
    tile = prequant_code_tile_rows(m, n, k, torch.bfloat16)
    pad = max(tile, 16)
    padded = -(-m // pad) * pad
    codes = torch.empty((padded, k), dtype=torch.uint8, device=device)
    scales = torch.empty(
        (-(-padded // 32) * 32, k // 32), dtype=torch.uint8, device=device
    )
    return codes, scales, tile


def mxfp8_gemm_shuffled(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    m: int,
    defer_reduce: bool = False,
    *,
    config: _Config | None = None,
) -> torch.Tensor | SkPartials:
    """``A @ W^T`` on a decode row for codes already in the (16, 16) layout
    ([ceil(m / tile) * tile, K], the tile from ``prequant_code_tile_rows``) and scales in
    AITER's shuffled layout ([ceil(rows / 32) * 32, K / 32]). With ``defer_reduce``,
    The QKV projection also tunes the split for a fused norm/RoPE/insert consumer: return
    ``SkPartials`` where measured faster, keeping the producer's code layout.
    An explicit ``config`` (tests/benchmarks) overrides both tables."""
    n, k = weight.shape[0], activation.shape[1]
    held = activation.shape[0]
    deferred = False
    if config is None:
        config = _select_prequant_config(m, n, k, out_dtype)
        if defer_reduce:
            table = config
            config = _deferred_qkv_config(m, n, k, config)
            deferred = config is not table
    if config.kernel not in _SHUFFLED_A_KERNELS:
        raise ValueError(f"no shuffled-A row for M {m}, N {n}, K {k}")
    if config.tile_m < 16:
        config = dataclasses.replace(config, tile_m=16)
    rows = (m + config.tile_m - 1) // config.tile_m * config.tile_m
    # a deferred row reads the first `rows` code rows of the producer's buffer: the (16, 16)
    # layout and the shuffled scales are 16- / 32-row-block major, so a prefix is its codes
    if (
        held != rows and not (deferred and rows <= held and held % 16 == 0)
    ) or activation_scale.shape[0] < (rows + 31) // 32 * 32:
        raise ValueError(
            f"shuffled activation {tuple(activation.shape)} / scale "
            f"{tuple(activation_scale.shape)} do not match M {m}, tile {config.tile_m}"
        )
    out = torch.empty((m, n), dtype=out_dtype, device=activation.device)
    result = _launch_decode(
        config,
        activation,
        activation_scale,
        weight,
        weight_scale,
        out,
        defer_reduce=defer_reduce and (m >= 17 or deferred) and config.split_k > 1,
    )
    if result is not None:
        return result
    return out


def mxfp8_gemm_prequant(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    m: int,
) -> torch.Tensor:
    """``A @ W^T`` [m, N] for codes a pre-quantizing producer wrote in the layout
    ``prequant_code_tile_rows`` picks for this call (norm.gemma_add_rmsnorm_h6144
    ``gemma_add_rmsnorm_mxfp8_for``, the all-reduce + norm communicators with
    ``gemm_weight``): the decode row on (16, 16) codes, else ``mxfp8_gemm`` on row-major
    codes; scales in AITER's shuffled layout either way."""
    n, k = weight.shape
    if m == 0:
        return torch.empty((0, n), dtype=out_dtype, device=weight.device)
    if prequant_code_tile_rows(m, n, k, out_dtype):
        return mxfp8_gemm_shuffled(
            activation, activation_scale, weight, weight_scale, out_dtype, m
        )
    return mxfp8_gemm(
        activation,
        activation_scale,
        weight,
        weight_scale,
        out_dtype,
        config=_select_prequant_config(m, n, k, out_dtype),
    )


def _launch_decode(
    config,
    activation,
    activation_scale,
    weight,
    weight_scale,
    out,
    a_bf16=False,
    *,
    defer_reduce=False,
):
    """One launch of the decode kernel over the whole [M, N] output (plus the split-K
    reduce when the row splits K over workgroups); ``a_bf16``: the activation is the bf16
    tensor itself and the kernel quantizes it."""
    from .compiled import ptr_arg

    m, n = out.shape
    k = weight.shape[1]
    exe = _decode_launcher(n, k, config, a_bf16)
    n_mb = (m + config.tile_m - 1) // config.tile_m
    grid = config.split_k * n_mb * (n // config.tile_n)
    stream = torch.cuda.current_stream()
    u8 = lambda t: t.view(torch.uint8).view(-1)  # noqa: E731
    if config.split_k == 1:
        run_compiled(
            exe, u8(activation), u8(weight), u8(out), u8(activation_scale), u8(weight_scale),
            m, activation_scale.numel() * activation_scale.element_size(), n_mb, grid, stream,
        )  # fmt: skip
        return
    tmp = torch.empty((config.split_k, m, n), dtype=torch.float32, device=out.device)
    run_compiled(
        exe, u8(activation), u8(weight), u8(tmp), u8(activation_scale), u8(weight_scale),
        m, activation_scale.numel() * activation_scale.element_size(), n_mb, grid, stream,
    )  # fmt: skip
    if defer_reduce:
        return SkPartials(tmp, config.split_k)
    run_compiled(
        _reduce_launcher((config.split_k, "bf16")), ptr_arg(tmp), ptr_arg(out),
        (m * n) // 2, m * n, stream, config.split_k, "bf16",
    )  # fmt: skip


def _launch_tiled(config, activation, activation_scale, weight, weight_scale, out):
    """``out = A @ W^T`` on an AITER or LDS-staged row (``config.tile_n`` divides N), with
    the split-K reduce when the row splits K."""
    from .compiled import ptr_arg

    m, k = activation.shape
    n = out.shape[1]
    out_dtype_name = "bf16" if out.dtype == torch.bfloat16 else "fp16"
    compiled_config = (
        n,
        k,
        config.tile_m,
        config.tile_n,
        config.tile_k,
        out_dtype_name,
        config.waves_per_eu,
        config.xcd_swizzle,
        config.split_k,
    )
    stream = torch.cuda.current_stream()
    if config.kernel == _STAGED_KERNEL:
        compiled_config += (config.waves_m, config.waves_n)
        dummy = _dummy_i32(activation.device)
        extra = (ptr_arg(dummy), ptr_arg(dummy), m, n, 0, stream)
    else:
        extra = (m, n, stream)
    gemm_exe = _gemm_launcher(config.kernel, compiled_config)
    if config.split_k == 1:
        run_compiled(
            gemm_exe,
            ptr_arg(out),
            ptr_arg(activation),
            ptr_arg(weight),
            ptr_arg(activation_scale),
            ptr_arg(weight_scale),
            *extra,
            *compiled_config,
        )
        return
    tmp = torch.empty(
        (config.split_k, m, n), dtype=torch.float32, device=activation.device
    )
    run_compiled(
        gemm_exe,
        ptr_arg(tmp),
        ptr_arg(activation),
        ptr_arg(weight),
        ptr_arg(activation_scale),
        ptr_arg(weight_scale),
        *extra,
        *compiled_config,
    )
    run_compiled(
        _reduce_launcher((config.split_k, out_dtype_name)),
        ptr_arg(tmp),
        ptr_arg(out),
        (m * n) // 2,
        m * n,
        stream,
        config.split_k,
        out_dtype_name,
    )


def warmup_mxfp8_gemm_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    max_num_tokens: int,
    out_dtype: torch.dtype,
) -> None:
    """Compile every variant a linear of this preshuffled weight's (N, K) launches for
    1..max_num_tokens rows (the table's rows through every entry, their activation
    quantizers; at K 6144 the fused norm + quant producer). The variants depend on the
    shape, not on the weight's values, so one call per shape is enough: later calls with
    the same key and no larger budget return at once. Frees the warm-up's buffers."""
    n, k = weight.shape
    key = (n, k, weight.device, out_dtype)
    if _warmed_weights.get(key, 0) >= max_num_tokens:
        return
    distinct = any(
        ROUTES[Key(n, k, x)] is not ROUTES[Key(n, k, x, mode="eager")] for x in INPUTS
    )
    for mode in ("graph", "eager") if distinct else ("graph",):
        token = _warmup_mode.set(mode)
        try:
            _warmup_weight(weight, weight_scale, max_num_tokens, out_dtype)
        finally:
            _warmup_mode.reset(token)
    if k == 6144:  # the fused add + norm + quant that writes this GEMM's codes
        warmup_for_gemm(weight.device)
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    _warmed_weights[key] = max_num_tokens


# warmup_mxfp8_gemm_weight's key -> the token budget it compiled for
_warmed_weights: dict[tuple, int] = {}


def _warmup_weight(weight, weight_scale, max_num_tokens, out_dtype) -> None:
    n, k = weight.shape
    representatives = {}
    for m in warmup_rows(n, k, max_num_tokens, _warmup_mode.get() or "graph"):
        for allow_decode in (True, False):
            config = _select_config(m, n, k, out_dtype, allow_decode)
            prequant = _select_prequant_config(m, n, k, out_dtype)
            key: tuple = (config, prequant, _deferred_qkv_config(m, n, k, prequant))
            if config.kernel in _FOURWAVE_KERNELS:
                # the remainder round's sub-tile kernels are launchers of their own
                key += tuple(tiles for tiles, _, _ in _fourwave_plan(m, n, config))
            representatives.setdefault(key, m)
    for m in representatives.values():
        activation = weight.new_zeros((m, k))
        scales = torch.full(
            ((m + 31) // 32 * 32, k // 32),
            127,
            dtype=weight_scale.dtype,
            device=weight.device,
        )
        mxfp8_gemm(
            activation,
            scales,
            weight,
            weight_scale,
            out_dtype,
        )
        # the layer path: the row's activation quantizer + the same kernel
        mxfp8_linear(
            weight.new_zeros((m, k), dtype=out_dtype),
            weight,
            weight_scale,
            out_dtype,
        )
        # a producer of (16, 16) codes: the plain decode kernel (also for a fused row)
        tile = prequant_code_tile_rows(m, n, k, out_dtype)
        if tile:
            rows = (m + tile - 1) // tile * tile
            mxfp8_gemm_shuffled(
                weight.new_zeros((rows, k)),
                torch.full(
                    ((rows + 31) // 32 * 32, k // 32), 127,
                    dtype=weight_scale.dtype, device=weight.device,
                ),
                weight, weight_scale, out_dtype, m,
            )  # fmt: skip
            prequant = _select_prequant_config(m, n, k, out_dtype)
            if _deferred_qkv_config(m, n, k, prequant) != prequant:
                mxfp8_gemm_shuffled(
                    weight.new_zeros((rows, k)),
                    torch.full(
                        ((rows + 31) // 32 * 32, k // 32),
                        127,
                        dtype=weight_scale.dtype,
                        device=weight.device,
                    ),
                    weight,
                    weight_scale,
                    out_dtype,
                    m,
                    defer_reduce=True,
                )
    # the activation quantizer's variants: (K, layout, rows per wave), the row-major
    # codes switch to PREFILL_RPW from PREFILL_ROWS rows
    from .mxfp8_gemm_kernel import PREFILL_ROWS

    for rows in (1, PREFILL_ROWS):
        if rows > max_num_tokens:
            continue
        x = weight.new_zeros((rows, k), dtype=out_dtype)
        mxfp8_e4m3_quantize_aiter(x)
        mxfp8_e4m3_quantize_shuffled(x, 16)


def prepare(
    weight, weight_scale, *, max_rows: int, inplace: bool = False
) -> Prepared | str:
    """Pack a copy by default, or reuse checkpoint storage with inplace=True.

    Use E4M3 codes and one E8M0 scale per 32 values along K. Accumulate
    in FP32 and round to BF16. test_minimax_m31_mxfp8_linear.py defines the
    block rounding and checks power-of-two inputs exactly."""
    from . import tables

    if reason := _weight_blocker(weight, weight_scale):
        return reason
    if not 1 <= max_rows <= tables.MAX_ROWS:
        return f"max_rows must be between 1 and {tables.MAX_ROWS}"
    if not weight.is_contiguous() or not weight_scale.is_contiguous():
        return "expected contiguous checkpoint tensors"
    if getattr(weight, "is_shuffled", False):
        return "expected checkpoint layout, got shuffled weight"
    if (
        weight.device.type != "cuda"
        or getattr(
            torch.cuda.get_device_properties(weight.device), "gcnArchName", ""
        ).split(":")[0]
        != "gfx950"
    ):
        return "requires gfx950"
    with torch.cuda.device(weight.device):
        packed, scales = preshuffle_mxfp8_weight(weight, weight_scale)
        if inplace:
            weight.copy_(packed)
            weight_scale.copy_(scales)
            return _PreparedLinear(weight, weight_scale, max_rows)
    return _PreparedLinear(packed, scales, max_rows)
