# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4's launches on gfx950 (RFC #43949), on random weights in SGLang's layouts.
Under torchrun at TP4, at every width the spec builds:

- the second cycle's two-bank launch equals the single-bank launch on one cache that holds
  both banks, bitwise, with the rows' own rotary factors too, and an f32 attention within
  the single-bank launch's distance (``glm53/check_loop.py``);
- the shared expert as two MXFP4 terms equals the one tensor they add up to
  (``glm53/check_terms.py``);
- each kind with the options its width is served with equals the build without them,
  bitwise, also on rows that route alike; at 4 rows, against the launch that reads an
  expert once, which equals the one that reads it a row up to the order of a sum
  (``glm53/check_build.py``, ``glm53/check_share.py``);
- a first cycle's launches and the second's write exactly their live rows' cache rows, each
  in its own bank, and a graph of them replays the eager step, on both KV formats; slot 0
  from the tokens equals the dense launch, and the tail is within its bounds
  (``glm53/check_layer.py``);
- the draft's launches equal the plain ones on their entry (``glm53/check_nextn.py``).

The fail-stop runs on a server (``test/e2e/test_glm54_server.py``).

Each script also plants faults that its checks must see. On one GPU, the loop's edges equal
SGLang's eager ops, and no step compiles the table launch after ``prewarm``."""

import functools
import itertools
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.test.test_utils import CustomTestCase

from sgl_amd_mono.glm54 import spec


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


SCRIPTS = Path(__file__).with_name("glm53")
# The PR test (MONO_CI_QUICK_KERNELS=1) takes the widths of one and three requests of a
# four-token chain; the nightly every width.
WIDTHS = (4, 12) if os.environ.get("MONO_CI_QUICK_KERNELS") else spec.WIDTHS
SERVED = ("--mxfp4", "--native-fp4")
KV = ("fp8", "bf16")  # the MLA cache formats the spec admits


def _options(width: int) -> str:
    """The build options the MoE launches of ``width`` rows are served with."""
    items = spec.moe_options(width).items()
    return ",".join(k if v is True else f"{k}={v}" for k, v in items)


@unittest.skipIf(_gfx950_gpus() < 4, "needs 4 gfx950 GPUs")
class TestMonoGlm54Kernels(CustomTestCase):
    def _run(self, script: str, *args) -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node=4",
            "--master-port=29654",
            str(SCRIPTS / script),
            *map(str, args),
        ]
        env = {**os.environ, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"}
        result = subprocess.run(cmd, env=env, timeout=3600)
        self.assertEqual(result.returncode, 0, " ".join(map(str, (script, *args))))

    def test_the_two_bank_launch_equals_one_joined_cache(self):
        rows = ",".join(map(str, WIDTHS))
        for kv in KV:
            with self.subTest(kv=kv):
                self._run("check_loop.py", "--rows", rows, *SERVED, "--kv", kv)

    def test_the_shared_expert_s_terms_add_up(self):
        rows = ",".join(map(str, WIDTHS))
        self._run("check_terms.py", "--rows", rows)

    def test_four_rows_that_read_an_expert_once(self):
        self._run("check_share.py")

    def test_the_served_options_change_no_value(self):
        for width in WIDTHS:
            options = _options(width)
            against = ("--against", "share_reads") if "share_reads" in options else ()
            moe = ("--kinds", "loop,shared,index", "--options", options, *against)
            dense = ("--kinds", "dense", "--options", "lean")
            for kinds, kv in itertools.product((moe, dense), KV):
                with self.subTest(width=width, kinds=kinds[1], kv=kv):
                    self._run("check_build.py", "--rows", width, *kinds, "--kv", kv)

    def test_the_cycles_write_their_rows_and_replay(self):
        for width, kv in itertools.product(WIDTHS, KV):
            with self.subTest(width=width, kv=kv):
                self._run(
                    "check_layer.py",
                    "--kind",
                    "looped",
                    "--launches",
                    8,
                    "--rows",
                    width,
                    "--rowsets",
                    "p0,p1",
                    "--writes",
                    "--replays",
                    20,
                    "--kv",
                    kv,
                )

    def test_slot_0_from_the_tokens_and_the_tail(self):
        rows = ("--rows", ",".join(map(str, WIDTHS)), "--glm54")
        embed = ("--kind", "embed", "--launches", 1, "--rowsets", "p0,p1", *rows)
        for kv in KV:
            with self.subTest(kv=kv):
                self._run(
                    "check_layer.py", *embed, "--check-embed", "--writes", "--kv", kv
                )
        self._run(
            "check_layer.py", "--kind", "head", "--launches", 0, "--check-head", *rows
        )

    def test_the_draft_s_launches_equal_the_plain_ones_on_their_entry(self):
        rows = ",".join(map(str, WIDTHS))
        for kv in KV:
            with self.subTest(kv=kv):
                self._run("check_nextn.py", "--rows", rows, "--rope-rows", "--kv", kv)


@unittest.skipIf(_gfx950_gpus() < 1, "needs a gfx950 GPU")
class TestMonoGlm54Edges(CustomTestCase):
    def test_the_loop_s_edges_equal_the_eager_ops(self):
        # SGLang's blend_cycle_output and damp_beta: the blend bitwise, the factor within
        # two bf16 steps (its sums run in another order)
        from sgl_amd_mono.glm53.gfx950.config import HIDDEN
        from sgl_amd_mono.glm54.edge import loop_edge

        g = torch.Generator("cuda").manual_seed(5)
        for W in spec.WIDTHS:
            z, kept = (
                (s * torch.randn(W, HIDDEN, generator=g, device="cuda")).bfloat16()
                for s in (3.0, 2.0)
            )
            beta = torch.rand(W, generator=g, device="cuda").bfloat16()
            gate = torch.nn.Linear(HIDDEN, 1, device="cuda", dtype=torch.bfloat16)
            h, next_beta = torch.empty_like(z), torch.empty_like(beta)
            loop_edge(z, kept, beta, gate, h, next_beta)
            want = kept + beta[:, None] * (z - kept)
            self.assertTrue(torch.equal(h, want), f"blend at {W} rows")
            x = torch.nn.functional.rms_norm(want, (HIDDEN,))
            factor = torch.sigmoid(gate(x))[:, 0]
            off = (next_beta.float() - factor.float()).abs().max().item()
            self.assertLessEqual(off, 2 * 2.0**-8, f"factor at {W} rows")
            loop_edge(z, None, None, gate, h, next_beta)
            self.assertTrue(torch.equal(h, z), f"copy at {W} rows")

    def test_the_experts_new_storage_leaves_no_memory_unused(self):
        # what the allocator keeps and nothing uses is taken from the KV cache
        from sgl_amd_mono.glm53.gfx950.config import HIDDEN
        from sgl_amd_mono.glm54.weights import NAMES, fuse_shared_expert

        def unused():
            torch.cuda.empty_cache()
            return torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

        u8 = functools.partial(torch.zeros, dtype=torch.uint8, device="cuda")
        bf16 = functools.partial(torch.randn, dtype=torch.bfloat16, device="cuda")
        inter = 2048 // 4  # a rank's at TP 4
        sizes = ((2 * inter, HIDDEN // 2), (2 * inter, HIDDEN // 32))
        sizes += ((HIDDEN, inter // 2), (HIDDEN, inter // 32))
        before, layers, copies = unused(), [], {}
        for _ in range(3):
            experts = SimpleNamespace(
                **{
                    k: torch.nn.Parameter(u8(256, *s), False)
                    for k, s in zip(NAMES, sizes)
                }
            )
            shared = SimpleNamespace(
                gate_up_proj=SimpleNamespace(weight=bf16(2 * inter, HIDDEN)),
                down_proj=SimpleNamespace(weight=bf16(HIDDEN, inter)),
            )
            layers.append(SimpleNamespace(experts=experts, shared_experts=shared))
        for i, moe in enumerate(layers):
            fuse_shared_expert(moe, i, copies, spec.SHARED_TERMS)
        self.assertLess(unused() - before, 64 << 20)

    def test_no_step_compiles_the_table_launch(self):
        # ``prewarm`` compiles it at load, for every step's sizes and buffers
        from sgl_amd_mono.glm54 import tables

        z = functools.partial(torch.zeros, device="cuda")
        i32, i64, bf16 = torch.int32, torch.int64, torch.bfloat16
        cos_sin, axis_map = z(4096, 64, dtype=bf16), z(32, dtype=i64)
        tables.prewarm(cos_sin, axis_map)
        compiled = tables._loop_rows.device_caches[torch.cuda.current_device()][0]
        kinds = len(compiled)
        self.assertGreaterEqual(kinds, 3)
        # a server's: graph buffers of its most rows, the request table, the slot map
        mrope, table = z(3, 48, dtype=i64), z(9, 4101, dtype=i32)
        loc, positions, requests = (z(48, dtype=i64) for _ in range(3))
        to_window = z(50001, dtype=i64)
        for (tokens, S), slot_map in itertools.product(
            ((1, 1), (1, 3), (4, 4), (4, 12), (6, 6)), (to_window, None)
        ):
            W = next(w for w in spec.WIDTHS if w >= S)
            cos, sin = z(W, 32, dtype=bf16), z(W, 32, dtype=bf16)
            window, own = z(W, tables.WINDOW + 1, dtype=i32), z(W, dtype=i64)
            bank = tables.WindowLookup(
                req_to_token=table,
                req_rows=requests[: S // tokens],
                tokens_per_req=tokens,
                out_cache_loc=loc[:S],
                positions=positions[:S],
                to_window=slot_map,
            )
            for more in ((), (bank, window, own)):
                tables.loop_rows(cos, sin, cos_sin, axis_map, mrope[:, :S], S, *more)
        self.assertEqual(len(compiled), kinds)


if __name__ == "__main__":
    unittest.main()
