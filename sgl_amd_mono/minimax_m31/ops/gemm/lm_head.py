# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host side of the lm_head shard GEMM: the load-time weight layout, the tile by M, the launch, the warm-up."""

import functools

import torch

from ..common.launch import run_compiled
from ..common.warm_up import entry
from . import draft_head
from .kernels.lm_head import MT_MAX, compile_head
from .lm_head_constants import K, N

MAX_M = 2048


def supports(w: torch.Tensor, bias: torch.Tensor | None = None) -> bool:
    """Whether ``w`` is the [50016, 6144] bf16 contiguous shard this GEMM (and ``shuffle_weight_``) takes; the GEMM
    has no bias."""
    return (
        bias is None
        and tuple(w.shape) == (N, K)
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
    )


def shuffle_weight(w: torch.Tensor) -> torch.Tensor:
    """Permute into [3126, 96, 16, 64] tiles once, before graph capture."""
    assert w.shape == (N, K) and w.dtype == torch.bfloat16
    return w.view(N // 16, 16, K // 64, 64).permute(0, 2, 1, 3).contiguous().view(N, K)


def m_tile_fragments(m: int) -> int:
    """16-row fragments per wave. Keep the fewest M tiles, then balance their sizes.

    Four waves cover 1-128 rows; eight waves cover two M halves above that range.
    """
    if m <= 16 * MT_MAX:
        return (m + 15) // 16
    # Keep the fewest M tiles, then balance their fragment count. This
    # avoids padding 448/896 draft rows to 512/1024 compute rows.
    tiles = (m + 255) // 256
    return (m + tiles * 32 - 1) // (tiles * 32)


def m_halves(m: int) -> int:
    return 1 if m <= 16 * MT_MAX else 2


_kernel = functools.cache(compile_head)


def _bf16_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    row_indices: torch.Tensor | None = None,
    publish: tuple | None = None,
) -> torch.Tensor | None:
    """Multiply by the load-time shuffled shard, accumulating in FP32.

    A row map writes directly to an exchange slot. Contiguous input can
    use a caller-owned BF16 result. Both paths are safe for graph replay.
    """
    assert (row_indices is None) == (publish is None), (
        "row_indices and publish go together"
    )
    if publish is not None:
        pool, slot_bytes, counter, flag = publish
        m = row_indices.numel()
        assert out is None and 1 <= m and m * N * 2 <= slot_bytes
        assert counter.dtype == torch.int32 and counter.device == x.device
        assert (
            x.ndim == 2
            and x.shape[1] == K
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )
        assert (
            w.shape == (N, K)
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.device == x.device
        )
        assert (
            row_indices.ndim == 1
            and row_indices.dtype == torch.int64
            and row_indices.is_contiguous()
        )
        assert (
            row_indices.device == x.device
            and x.numel() * x.element_size() <= 0xFFFFFFFF
            and m <= MAX_M
        )
        mt, mh = m_tile_fragments(m), m_halves(m)
        rows = 16 * mt * mh
        exe = _kernel(mt, mh, large=m > 192, publish=True)
        run_compiled(
            exe,
            x.data_ptr(),
            w.data_ptr(),
            pool,
            row_indices,
            x.shape[0],
            m,
            (m + rows - 1) // rows,
            counter,
            slot_bytes,
            flag,
            torch.cuda.current_stream(),
        )
        return None
    m = x.shape[0]
    assert (
        x.ndim == 2
        and x.shape[1] == K
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )
    assert w.shape == (N, K) and w.dtype == torch.bfloat16 and w.is_contiguous()
    if out is None:
        out = torch.empty(m, N, dtype=torch.bfloat16, device=x.device)
    assert out.shape == (m, N) and out.dtype == torch.bfloat16 and out.is_contiguous()
    if m > MAX_M:
        for i in range(0, m, MAX_M):
            _bf16_gemm(x[i : i + MAX_M], w, out[i : i + MAX_M])
        return out
    assert x.device == w.device == out.device
    if m:
        mt, mh = m_tile_fragments(m), m_halves(m)
        rows = 16 * mt * mh
        exe = _kernel(mt, mh, large=m > 192, publish=False)
        run_compiled(
            exe,
            x.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            m,
            (m + rows - 1) // rows,
            torch.cuda.current_stream(),
        )
    return out


def _mode(x, w, out=None, *, row_indices=None, publish=None):
    """What a call fixes about its kernels besides M (``sgl_amd_mono.minimax_m31.ops.common.warm_up``): the call form."""
    return "publish" if publish is not None else "contiguous"


_KEEP: list = []  # the private publish slot of the warm-up call being made


def _inputs(mode, n, x, w, out=None, *, row_indices=None, publish=None):
    """One warm-up call at ``n`` rows (zeros, row 0). A variant compiled before the warm-up launches even in
    compile-only mode, so a publish call gets a private slot pair, counter and flag, never the caller's exchange."""
    if mode == "contiguous":
        return (torch.zeros(n, K, dtype=torch.bfloat16, device=x.device), w), {}
    idx = torch.zeros(n, dtype=torch.int64, device=x.device)
    slot_bytes = n * N * 2
    _KEEP[:] = [
        torch.empty(2 * slot_bytes, dtype=torch.uint8, device=x.device),
        torch.zeros(1, dtype=torch.int32, device=x.device),
        torch.zeros(16, dtype=torch.int32, device=x.device),
    ]
    publish = (_KEEP[0].data_ptr(), slot_bytes, _KEEP[1], _KEEP[2].data_ptr())
    return (x, w), {"row_indices": idx, "publish": publish}


# one row count per tile variant: the small tiles, the narrow and wide eight-wave tiles (m_tile_fragments, m_halves,
# large above 192 rows); every other row count up to MAX_M reuses one of these 14
WARMUP_ROWS = (
    [16 * mt for mt in range(1, MT_MAX + 1)]
    + [32 * mt for mt in range(5, MT_MAX + 1)]
    + [300, 513]
)
WARMUP_MODES = ("contiguous", "publish")

bf16_gemm_n50016_k6144 = entry(
    "gemm/bf16_n50016_k6144", mode=_mode, sizes=lambda mode: WARMUP_ROWS, inputs=_inputs
)(_bf16_gemm)


def _warm_up(w, mode):
    """Compile using the already packed weights and a private exchange slot."""
    device = w.device
    x = torch.zeros(max(WARMUP_ROWS), K, dtype=torch.bfloat16, device=device)
    indices = torch.arange(x.shape[0], dtype=torch.int64, device=device)
    publish = None
    if (
        mode == "publish"
    ):  # a private scratch slot pair, counter and flag (no peer is involved)
        slot_bytes = x.shape[0] * N * 2
        pool = torch.empty(2 * slot_bytes, dtype=torch.uint8, device=device)
        counter = torch.zeros(1, dtype=torch.int32, device=device)
        flag = torch.zeros(16, dtype=torch.int32, device=device)
        publish = (pool.data_ptr(), slot_bytes, counter, flag.data_ptr())
    for m in WARMUP_ROWS:
        if mode == "contiguous":
            bf16_gemm_n50016_k6144(x[:m], w)
        else:
            bf16_gemm_n50016_k6144(x, w, row_indices=indices[:m], publish=publish)
    torch.cuda.synchronize(device)


def prepare(weight):
    """Prepare one vocabulary shard for target and draft scoring.

    The target uses BF16 weights. The draft uses E4M3 with E8M0 scales
    per 32 values. Both accumulate in FP32. gemm/bf16_n50016_k6144 and
    gemm/mxfp8_n50016_k6144 check exact results on integer products."""
    if not supports(weight) or not weight.is_cuda:
        return f"expected a contiguous BF16 head [{N},{K}] on the active device"
    return LanguageHead(weight)


class LanguageHead:
    """Both projections share a checkpoint. Keep their capture addresses on reload."""

    def __init__(self, weight):
        self.target = shuffle_weight(weight)
        self.draft = draft_head.pack_mxfp8_weight(weight)
        draft_head.preallocate_workspace(1024, weight.device)

    def reload(self, weight):
        if not supports(weight) or weight.device != self.target.device:
            raise ValueError("language head shape, dtype or device changed on reload")
        self.target.copy_(shuffle_weight(weight))
        for dst, src in zip(
            self.draft, draft_head.pack_mxfp8_weight(weight), strict=True
        ):
            dst.copy_(src)

    def warm_up(self):
        for mode in WARMUP_MODES:
            _warm_up(self.target, mode)
        for publish in (False, True):
            draft_head.warmup_mxfp8_gemm_n50016_k6144(
                self.target.device, publish=publish
            )

    def blocker(self, x, *, out=None):
        if (
            x.ndim != 2
            or not 0 < x.shape[0] <= MAX_M
            or x.shape[1] != K
            or x.dtype != torch.bfloat16
            or x.device != self.target.device
            or not x.is_contiguous()
        ):
            return f"expected 1..{MAX_M} contiguous BF16 rows of width {K}"
        if out is not None and (
            out.dtype != torch.bfloat16
            or out.device != x.device
            or out.shape != (x.shape[0], N)
            or not out.is_contiguous()
        ):
            return f"expected contiguous BF16 output of width {N}"
        return None

    def __call__(self, x, *, out=None, row_indices=None, publish=None):
        return bf16_gemm_n50016_k6144(
            x,
            self.target,
            out=out,
            row_indices=row_indices,
            publish=publish,
        )

    def project_draft(self, x, *, row_indices=None, publish=None):
        return draft_head.mxfp8_gemm_n50016_k6144(
            x,
            self.draft,
            row_indices=row_indices,
            publish=publish,
        )
