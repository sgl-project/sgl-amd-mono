# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/activation/swiglu_oai_mxfp8_i3072/host.py
#   amd_kernels/norm/allreduce_gemma_bf16_mxfp8_h6144/host.py
"""The draft block: residual reductions whose MXFP8 output feeds the next local projection, and its paired FFN."""

import functools
import struct

import torch
import torch.distributed as dist

from sgl_amd_mono.common.operators import lookup

from . import device as dev
from . import draft_block_kernel, ipc, peer
from .compiled import run_compiled
from .draft_block_kernel import (
    I,
    compile_allreduce_gemma_bf16_mxfp8,
    compile_allreduce_gemma_bf16_oneshot_pull_ack,
    compile_mxfp8_gateup_swiglu_bf16,
    compile_swiglu_oai_mxfp8,
)
from .mxfp8_linear import _f32_bits, prequant_code_tile_rows
from .residual import GraphInputs
from .tables import NORM_ROWS_PER_GROUP

# Compile cache + launch wrapper of the SwiGLU-OAI + MXFP8 quant kernel.

_get_kernel = functools.cache(compile_swiglu_oai_mxfp8)


def swiglu_oai_mxfp8(
    gate_up: torch.Tensor,  # [m, 2 * 3072] bf16, unit column stride (split layout: gate | up)
    alpha: float,
    beta: float,
    limit: float,
    code_tile_rows: int = 0,
    form: str = "bf16_chain",
    q_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes, scales) of ``quantize(swiglu(gate_up))`` for the down GEMM: codes row-major [m, I]
    (``code_tile_rows`` 0) or in the decode GEMM's (16, 16) layout, rows padded to the tile (padding rows
    unwritten); e8m0 scales [ceil(rows / 32) * 32, I / 32] in AITER's shuffled layout (padding unwritten).
    ``form``: the SwiGLU numerics, the caller's (``bf16_chain`` = the draft's aten chain, ``fp32`` = the
    target's ``swiglu_oai_split``)."""
    m = gate_up.shape[0]
    assert (
        gate_up.dtype == torch.bfloat16
        and gate_up.shape[1] == 2 * I
        and gate_up.stride(1) == 1
    )
    shuffled = code_tile_rows > 0
    if shuffled:
        assert code_tile_rows % 16 == 0
        rows = (m + code_tile_rows - 1) // code_tile_rows * code_tile_rows
    else:
        rows = m
    q = (
        q_out
        if q_out is not None
        else torch.empty((rows, I), dtype=torch.float8_e4m3fn, device=gate_up.device)
    )
    s = (
        scale_out
        if scale_out is not None
        else torch.empty(
            ((rows + 31) // 32 * 32, I // 32), dtype=torch.uint8, device=gate_up.device
        )
    )
    assert q.shape[0] >= rows and q.shape[1] == I and q.is_contiguous()
    assert (
        s.shape[0] >= (rows + 31) // 32 * 32
        and s.shape[1] == I // 32
        and s.is_contiguous()
    )
    if m:
        run_compiled(
            _get_kernel(form, shuffled, 17 <= m <= 128),
            gate_up.data_ptr(),
            q.data_ptr(),
            s.data_ptr(),
            q.numel() * q.element_size(),
            s.numel(),
            m,
            gate_up.stride(0),
            _f32_bits(alpha),
            _f32_bits(beta),
            _f32_bits(limit),
            torch.cuda.current_stream(),
        )
    return q, s


def warmup_swiglu_oai_mxfp8(
    device: torch.device | None = None, forms=("bf16_chain", "fp32")
) -> None:
    """Compile every variant (each form x row-major / tiled codes; the row count is a runtime argument) before
    serving or graph capture (README rule 4)."""
    for m in (16, 128):
        x = torch.zeros((m, 2 * I), dtype=torch.bfloat16, device=device or "cuda")
        for form in forms:
            for tile in (0, 16):
                swiglu_oai_mxfp8(x, 1.0, 0.0, 1.0, tile, form)


# Paired MXFP8 projection and BF16 SwiGLU for the DSpark draft.

_gate_up_kernel = functools.cache(compile_mxfp8_gateup_swiglu_bf16)


def mxfp8_gateup_swiglu_bf16(
    activation,
    activation_scale,
    weight,
    weight_scale,
    m,
    alpha=1.702,
    beta=1.0,
    limit=7.0,
):
    """Project the paired gate and up tiles from the preceding quantized norm."""
    assert 1 <= m <= 8
    assert (
        activation.shape == (16, 6144)
        and activation.element_size() == 1
        and activation.is_contiguous()
    )
    assert (
        weight.shape == (6144, 6144)
        and weight.element_size() == 1
        and weight.is_contiguous()
    )
    assert activation_scale.shape[0] >= 32 and activation_scale.shape[1] == 192
    out = torch.empty((m, 3072), device=activation.device, dtype=torch.bfloat16)
    u8 = lambda t: t.view(torch.uint8).view(-1)
    bits = lambda v: struct.unpack("<i", struct.pack("<f", v))[0]
    run_compiled(
        _gate_up_kernel(),
        u8(activation),
        u8(weight),
        u8(out),
        u8(activation_scale),
        u8(weight_scale),
        m,
        activation_scale.numel(),
        bits(alpha),
        bits(beta),
        bits(limit),
        torch.cuda.current_stream(),
    )
    return out


# TP4 graph registration and eager staging for the bf16-row norm rule.


@functools.cache
def _reduce_norm_kernel(rpw, tiled, quantized, owner, use_int8_p1=False):
    return compile_allreduce_gemma_bf16_mxfp8(rpw, tiled, quantized, owner, use_int8_p1)


@functools.cache
def _oneshot_kernel(tiled, quantized):
    return compile_allreduce_gemma_bf16_oneshot_pull_ack(tiled, quantized)


def _use_int8_p1(rows: int) -> bool:
    return rows >= 128


# Below this row count the owner form is slower (7 rows: 8.13 vs 7.63 us): the
# owned-residual calls run the all-row form, which reads and writes every residual row.
OWNER_MIN_ROWS = 32


def owned_rows(rows, rank):
    """[start, stop) of the rows whose sum, residual and norm ``rank`` owns."""
    q = (rows + 3) // 4
    return min(rank * q, rows), min((rank + 1) * q, rows)


class Bf16ArNormComm(GraphInputs):
    """One communicator per stream, created collectively on four ranks.

    Inside ``capture()``, peer graph inputs are read in place. Eager calls stage
    inputs into alternating shared slots, then launch the same kernel. A completed
    call has observed every peer start that call; therefore all peers finished
    the call two slots ago. This prevents a fast rank overwriting a slow peer's
    previous input. Graph calls require the ``capture()`` context. All ranks call the
    same operations in the same order; close only after graph work completes.
    """

    def __init__(self, rank, group, device):
        if dist.get_world_size(group) != 4:
            raise ValueError("four ranks required")
        device = torch.device(device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.current_device() != device.index or dist.get_rank(group) != rank:
            raise ValueError("select this rank device before creating the communicator")
        super().__init__(rank, group, device)
        ptr, handle = peer.allocate_guarded(draft_block_kernel.BUF_BYTES)
        peers = peer.exchange(handle, rank, group)
        self.bufs = [
            ptr if r == rank else peer.open_guarded(peers[r]) for r in range(4)
        ]
        torch.as_tensor(
            ipc.DeviceBytes(ptr, draft_block_kernel.FLAG_BYTES), device=device
        ).zero_()
        torch.as_tensor(
            ipc.DeviceBytes(
                ptr + draft_block_kernel.ONESHOT_WFLAG_OFF,
                draft_block_kernel.ONESHOT_WFLAG_BYTES,
            ),
            device=device,
        ).zero_()
        self.counts = torch.zeros(
            draft_block_kernel.MAX_ROWS, dtype=torch.int32, device=device
        )
        self.oneshot_counts = torch.zeros(
            draft_block_kernel.ONESHOT_ROWS, dtype=torch.int32, device=device
        )
        sptr, shandle = ipc.allocate_shared_buffer_and_handle(
            2 * draft_block_kernel.MAX_ROWS * dev.H * 2
        )
        every = peer.exchange(shandle, rank, group)
        self.stage_ptrs = [
            sptr if r == rank else ipc.open_mem_handle(every[r]) for r in range(4)
        ]
        self.stage = (
            torch.as_tensor(
                ipc.DeviceBytes(sptr, 2 * draft_block_kernel.MAX_ROWS * dev.H * 2),
                device=device,
            )
            .view(torch.bfloat16)
            .view(2, draft_block_kernel.MAX_ROWS, dev.H)
        )
        self.stage_table = torch.tensor(
            [
                [
                    p + slot * draft_block_kernel.MAX_ROWS * dev.H * 2
                    for p in self.stage_ptrs
                ]
                for slot in range(2)
            ],
            dtype=torch.int64,
            device=device,
        )
        self._eager_call = 0
        peer.prepare(rank, self.bufs, device, -peer.PREFIX)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def _launch(self, x, residual, weight, eps, tile, quantized, owner=False):
        if not self.bufs:
            raise RuntimeError("communicator is closed")
        m = x.shape[0]
        if not (0 < m <= draft_block_kernel.MAX_ROWS and tuple(x.shape) == (m, dev.H)):
            raise ValueError("expected 1..2048 rows of hidden 6144")
        if (
            x.device != self.device
            or residual.device != self.device
            or weight.device != self.device
        ):
            raise ValueError("all tensors must be on the communicator device")
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("partial must be contiguous bf16")
        if (
            residual.shape != x.shape
            or residual.dtype != x.dtype
            or residual.stride(1) != 1
            or residual.stride(0) % 8
        ):
            raise ValueError(
                "residual must be bf16 with a row stride divisible by eight"
            )
        if (
            tuple(weight.shape) != (dev.H,)
            or weight.dtype != x.dtype
            or not weight.is_contiguous()
        ):
            raise ValueError("weight must be contiguous bf16 [6144]")
        if tile < 0 or tile % 16:
            raise ValueError("code tile rows must be zero or a multiple of 16")
        if self.capturing and torch.cuda.is_current_stream_capturing():
            xs = self._row(x)
        else:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "graph calls require the communicator capture() context"
                )
            slot = self._eager_call % 2
            self._eager_call += 1
            self.stage[slot, :m].copy_(x)
            xs = self.stage_table[slot].data_ptr()
        padded = (m + max(tile, 1) - 1) // max(tile, 1) * max(tile, 1)
        out = torch.empty(
            (padded if quantized else m, dev.H),
            dtype=torch.float8_e4m3fn if quantized else torch.bfloat16,
            device=self.device,
        )
        scales = (
            torch.empty(
                ((padded + 31) // 32 * 32, dev.H // 32),
                dtype=torch.uint8,
                device=self.device,
            )
            if quantized
            else None
        )
        res = torch.empty_like(x)
        owner = owner and m >= OWNER_MIN_ROWS
        if m <= draft_block_kernel.ONESHOT_ROWS and not owner:
            run_compiled(
                _oneshot_kernel(tile > 0, quantized),
                m,
                self.rank,
                xs,
                *self.bufs,
                self.oneshot_counts.data_ptr(),
                residual.stride(0),
                residual.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                scales.data_ptr() if quantized else 0,
                res.data_ptr(),
                out.numel() * out.element_size(),
                scales.numel() if quantized else 0,
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
            return (out, scales, res) if quantized else (out, res)
        run_compiled(
            _reduce_norm_kernel(
                lookup(NORM_ROWS_PER_GROUP, m).config,
                tile > 0,
                quantized,
                owner,
                _use_int8_p1(m),
            ),
            m,
            self.rank,
            xs,
            *self.bufs,
            self.counts.data_ptr(),
            residual.stride(0),
            residual.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            scales.data_ptr() if quantized else 0,
            res.data_ptr(),
            out.numel() * out.element_size(),
            scales.numel() if quantized else 0,
            _f32_bits(eps),
            torch.cuda.current_stream(),
        )
        return (out, scales, res) if quantized else (out, res)

    def ar_add_rmsnorm(self, x, residual, weight, eps=1e-6, owned_residual=False):
        """``owned_residual``: from ``OWNER_MIN_ROWS`` rows on, only this rank's
        ``owned_rows`` of ``residual`` are read and of the residual output written; the
        owner norms its rows and the peers copy the bf16 result. Fewer rows run the
        all-row form. So pass a full residual or the residual output of an
        ``owned_residual`` call of the same row count. Outputs equal the default form's
        bit for bit."""
        return self._launch(x, residual, weight, eps, 0, False, owned_residual)

    def ar_add_rmsnorm_mxfp8(
        self, x, residual, weight, eps=1e-6, code_tile_rows=16, owned_residual=False
    ):
        """``owned_residual``: as in ``ar_add_rmsnorm``; the peers copy the owner's
        codes and scale bytes (about half the bytes of a bf16 row)."""
        return self._launch(
            x, residual, weight, eps, code_tile_rows, True, owned_residual
        )

    def owned_rows(self, rows):
        return owned_rows(rows, self.rank)

    def warm_up(self, weight, eps=1e-6):
        """Compile all row tiers, both code layouts, bf16 output and both residual
        forms collectively (the 1-row tier's owner form from 224 rows)."""
        for rows, forms in (
            (7, (False,)),
            (128, (False, True)),
            (224, (False, True)),
            (448, (False, True)),
            (896, (False, True)),
            (1792, (False, True)),
        ):
            x = torch.zeros((rows, dev.H), dtype=torch.bfloat16, device=self.device)
            for owner in forms:
                self.ar_add_rmsnorm(x, x, weight, eps, owner)
                for tile in (0, 16):
                    self.ar_add_rmsnorm_mxfp8(x, x, weight, eps, tile, owner)

    def close(self):
        self.stage = None
        peer.release(
            self.rank,
            self.group,
            self.device,
            self.stage_ptrs,
            guarded=(self.bufs,),
            borrowed=self._opened,
        )


# DSpark residual reductions and MXFP8 inputs for the next local projection.


class DraftBlock:
    def __init__(self, group, weight, eps, gate):
        self.weight, self.eps, self.gate = weight, eps, gate
        self.comm = Bf16ArNormComm(dist.get_rank(group), group, weight.device)

    def close(self):
        self.comm.close()

    def capture(self):
        return self.comm.capture()

    def warm_up(self):
        device = self.weight.device
        self.comm.warm_up(self.weight, self.eps)
        warmup_swiglu_oai_mxfp8(device=device, forms=("bf16_chain",))
        codes = torch.zeros((16, 6144), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.full((32, 192), 127, dtype=torch.uint8, device=device)
        mxfp8_gateup_swiglu_bf16(codes, scales, self.gate.weight, self.gate.scales, 8)

    def blocker(self, partial, residual, weight, eps, projection=None):
        if (
            partial.ndim != 2
            or partial.shape[1] != 6144
            or not 1 <= partial.shape[0] <= 2048
            or partial.shape != residual.shape
            or weight.shape != (6144,)
            or any(
                t.device != self.weight.device
                or t.dtype != torch.bfloat16
                or not t.is_contiguous()
                for t in (partial, residual, weight)
            )
        ):
            return "expected local BF16 draft partials and residuals"
        return None

    def __call__(self, partial, residual, weight, eps, projection=None):
        if projection is None:
            return self.comm.ar_add_rmsnorm(
                partial, residual, weight, eps, owned_residual=True
            )
        tile = prequant_code_tile_rows(partial.shape[0], *projection.weight.shape)
        return self.comm.ar_add_rmsnorm_mxfp8(
            partial, residual, weight, eps, code_tile_rows=tile, owned_residual=True
        )

    def down_partial(self, gate, down, q, scales, rows, alpha, limit):
        # The draft rounds intermediate activations to BF16, unlike the target.
        if rows <= 8 and q.shape[0] == 16:
            act = mxfp8_gateup_swiglu_bf16(
                q,
                scales,
                gate.weight,
                gate.scales,
                rows,
                alpha,
                1.0,
                limit,
            )
            return down(act)
        gate_up = gate((q, scales, rows))
        tile = prequant_code_tile_rows(rows, *down.weight.shape)
        codes, scales = swiglu_oai_mxfp8(
            gate_up, alpha, 1.0, limit, tile, form="bf16_chain"
        )
        return down((codes, scales, rows))


def prepare(group, weight, eps, gate, *, eligible):
    """Reduce draft partials before adding the BF16 residual and applying RMSNorm.

    The next projection can consume E4M3 codes and one E8M0 byte per
    32 channels. test_minimax_m31_draft_block.py checks the BF16 output
    exactly on representable inputs."""
    from .residual import peer_blocker

    error = None if eligible else "incompatible draft norms or reductions"
    if reason := peer_blocker(group, weight.device, error):
        return reason
    return DraftBlock(group, weight, eps, gate)
