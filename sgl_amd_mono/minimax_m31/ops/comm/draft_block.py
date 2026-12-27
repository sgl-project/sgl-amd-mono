# SPDX-License-Identifier: Apache-2.0
"""DSpark residual reductions and MXFP8 inputs for the next local projection."""

import torch
import torch.distributed as dist

from ..gemm.gate_up import mxfp8_gateup_swiglu_bf16, warmup_mxfp8_gateup_swiglu_bf16
from ..gemm.linear import prequant_code_tile_rows
from ..norm.rms import gemma_rmsnorm_mxfp8, warmup_gemma_rmsnorm_mxfp8
from ..norm.swiglu import swiglu_oai_mxfp8, warmup_swiglu_oai_mxfp8
from .reduce_norm import Bf16ArNormComm
from .reduce_residual import peer_blocker


def prepare(group, weight, eps, gate, *, eligible):
    error = None if eligible else "incompatible draft norms or reductions"
    if reason := peer_blocker(group, weight.device, error):
        return reason
    return DraftBlock(group, weight, eps, gate)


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
        warmup_gemma_rmsnorm_mxfp8(device=device)
        codes = torch.zeros((16, 6144), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.full((32, 192), 127, dtype=torch.uint8, device=device)
        warmup_mxfp8_gateup_swiglu_bf16(
            codes, scales, self.gate.weight, self.gate.scales, forms=("bf16_chain",)
        )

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

    def normalize(self, x, weight, eps, projection):
        tile = prequant_code_tile_rows(x.shape[0], *projection.weight.shape)
        return gemma_rmsnorm_mxfp8(x, weight, eps, tile)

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
                form="bf16_chain",
            )
            return down(act)
        gate_up = gate((q, scales, rows))
        tile = prequant_code_tile_rows(rows, *down.weight.shape)
        codes, scales = swiglu_oai_mxfp8(
            gate_up, alpha, 1.0, limit, tile, form="bf16_chain"
        )
        return down((codes, scales, rows))
