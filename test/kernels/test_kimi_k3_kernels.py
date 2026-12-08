"""The Kimi-K3 gfx950 monokernels against SGLang's ops (RFC #43949).

The launch checks run under torchrun at TP8 (``kimi_k3/check_*.py``). ``check_k2``
covers the layer launch: its o_proj and attention-TP reduce, its
attention-residual seam, its MoE, and then a graph replay. ``check_moe``
covers the MoE launch on its own, on both of aiter's expert layouts.

The all-reduce and the expert sharding require TP8. The SiTU epilogue check
needs only one gfx950 GPU: it compares the pre-store arithmetic in isolation."""

import subprocess
import sys
import unittest
from pathlib import Path

import pytest
import torch
from sglang.test.test_utils import CustomTestCase


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


CHECKS = Path(__file__).with_name("kimi_k3")


@unittest.skipIf(_gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
class TestMonoKimiK3Kernels(CustomTestCase):
    def _check(self, module: str, *args: str) -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node=8",
            "--master-port=29608",
            str(CHECKS / f"{module}.py"),
            *args,
        ]
        result = subprocess.run(cmd, timeout=1800)
        self.assertEqual(result.returncode, 0, f"{module} at TP8")

    def test_layer_launch(self):
        self._check("check_k2", "--replays", "50")

    def test_layer_launch_fp8_o_proj(self):
        # SGLang's Quark FP8 o_proj, in both of the layouts it may store it in
        for fmt in ("fp8", "fp8-shuffled"):
            with self.subTest(o_proj=fmt):
                self._check("check_k2", "--replays", "10", "--o-proj", fmt)

    def test_moe_launch(self):
        self._check("check_moe")


def _eval_situ(g, u, wide, enabled):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr.typing import Int64

    from sgl_amd_mono.common.mx import fp4x2
    from sgl_amd_mono.common.ops import butterfly, rsrc
    from sgl_amd_mono.kimi_k3.gfx950.attention.kda import ld_f32
    from sgl_amd_mono.kimi_k3.gfx950.stages.moe import e8m0_roundup, situ_aiter
    from sgl_amd_mono.kimi_k31.gfx950.stages.moe_front import _situ

    n = g.numel()
    assert n % 256 == 0
    act = _situ if wide else situ_aiter

    @flyc.kernel
    def kernel(ga: Int64, ua: Int64, out: Int64, scales: Int64, q: Int64):
        i = fx.block_idx.x * 256 + fx.thread_idx.x
        h = act(ld_f32(ga, i), ld_f32(ua, i), enabled)
        code = e8m0_roundup(butterfly(abs(h), (16, 8, 4, 2, 1), fx.max))
        bo.buffer_store(h, rsrc(out), i)
        bo.buffer_store(code, rsrc(scales), i)
        bo.buffer_store(fp4x2(h, h, code) & 15, rsrc(q), i)

    @flyc.jit
    def launch(
        ga: Int64, ua: Int64, out: Int64, scales: Int64, q: Int64, stream: fx.Stream
    ):
        kernel(ga, ua, out, scales, q).launch(
            grid=(n // 256,), block=(256,), stream=stream
        )

    out = torch.empty_like(g)
    codes = torch.empty_like(g, dtype=torch.int32)
    q = torch.empty_like(codes)
    launch(
        *(x.data_ptr() for x in (g, u, out, codes, q)),
        stream=torch.cuda.current_stream(),
    )
    return out, codes, q


@pytest.mark.skipif(_gfx950_gpus() < 1, reason="needs one gfx950 GPU")
@pytest.mark.parametrize("wide", [False, True], ids=["routed", "shared"])
def test_situ_1rcp(wide):
    from sgl_amd_mono.kimi_k3.spec import NUMERICS

    # Each edge occupies one MX block; the stress value therefore determines its own scale.
    vals = [
        100.0,
        1.0,
        -87.0,
        5.0,
        -20.0,
        -1000.0,
        0.0,
        -0.0,
        1e-6,
        -1e-6,
        -0.5,
        0.5,
        4.0,
        float("inf"),
        -float("inf"),
        float("nan"),
    ]
    v = torch.tensor(vals, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(9390)
    g = torch.cat(
        (
            v.repeat_interleave(len(vals)).repeat_interleave(32),
            3 * torch.randn(65536, device="cuda", generator=gen),
        )
    )
    u = torch.cat(
        (
            v.repeat(len(vals)).repeat_interleave(32),
            7 * torch.randn(65536, device="cuda", generator=gen),
        )
    )
    if wide:
        g, u = g.bfloat16().float(), u.bfloat16().float()
    g64, u64 = g.double(), u.double()
    ref = (
        100 * torch.tanh(g64 / 4) * torch.sigmoid(g64) * torch.tanh(u64 / 25)
    ).float()
    off, off_code, off_q = _eval_situ(g, u, wide, False)
    on, code, q = _eval_situ(g, u, wide, True)
    ok = ~ref.isnan()
    assert torch.equal(on.isnan(), ~ok)
    assert on[ok].isfinite().all()
    torch.testing.assert_close(on[ok], ref[ok], atol=2e-5, rtol=2e-6)
    neg = (g == -87) & (u == 5)
    assert (on[neg].abs() > 1e-37).all()
    torch.testing.assert_close(on[neg], ref[neg], atol=0.0, rtol=1e-5)
    i = vals.index(1.0) * 32  # g=100, u=1: unbounded wide tanh had inf * 0.
    assert on[i].bfloat16().item() == ref[i].bfloat16().item() == 4.0
    assert code[i].item() == 127 and q[i].item() == 6
    zeros = ((g == 0) | (u == 0)) & ok
    assert torch.equal(on[zeros].signbit(), (g.signbit() ^ u.signbit())[zeros])

    mix = slice(len(vals) ** 2 * 32, None)
    for other in (ref[mix].double(), off[mix].double()):
        rel = torch.linalg.vector_norm(
            on[mix].double() - other
        ) / torch.linalg.vector_norm(other)
        assert rel.item() < NUMERICS.bound("situ_1rcp.activation.rel")
    assert (on[mix].bfloat16() != ref[mix].bfloat16()).float().mean() < 0.001
    assert torch.equal(code[mix], off_code[mix])
    assert (q[mix] != off_q[mix]).float().mean() < 0.001


if __name__ == "__main__":
    unittest.main()
