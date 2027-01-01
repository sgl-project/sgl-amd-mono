# SPDX-License-Identifier: Apache-2.0
"""The FP8 linears' block quantizer on gfx942 as a stage calls it in two steps
(``minimax_m31/gfx942/fp8.py``: ``block_key`` then ``quant_words``, and ``lanes_key``
then ``quant_lanes`` for a block held one bf16 a lane), on CPU: that a workgroup
which quantizes K blocks both ways compiles for gfx942 within a resident workgroup's
budget with a clean LLVM log.

Compile only, in a process of its own with no GPU visible (the target is read once, at
import). What the functions compute is the kernel tests' to say, of the launches that
call them.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("flydsl", "aiter")),
    reason="needs FlyDSL and AITER",
)

REPO = Path(__file__).resolve().parents[2]
ARCH_ENV = ("SGLANG_AMD_MONO_ARCH", "FLYDSL_GPU_ARCH", "ARCH")

# One workgroup, two inputs. ``x``: a bf16 a thread, K blocks of 128 on two waves each;
# a wave leaves its key in LDS for the block's other wave, a thread in four stores the
# FP8 of four lanes and a thread a block the scale. ``y``: 8 bf16 a thread, a K block
# on 16 lanes of one wave; every thread stores its own FP8, a thread a block the scale.
# Run from a file: FlyDSL reads a traced function's source.
_PROBE = r"""
import json

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common.ops import CM_DEV, rsrc
from sgl_amd_mono.common.plan import THREADS
from sgl_amd_mono.minimax_m31.gfx942 import fp8, layer

NAME = "minimax_m31_gfx942_fp8_block_quant_probe"
WAVES = THREADS // 64
BLOCKS = THREADS // fp8.BLOCK
assert WAVES == 2 * BLOCKS


@flyc.jit
def _run(tid, x, xq, xs, y, yq, ys, keys):
    lane, wave = tid % 64, tid // 64
    # a bf16 a lane
    pair = fx.Int32(
        bo.buffer_load(rsrc(x, 2 * THREADS), tid // 2, vec_width=1, dtype=T.i32)
    )
    val = fx.Int32(((tid % 2) == 0).select(pair & 0xFFFF, (pair >> 16) & 0xFFFF))
    key = fp8.lanes_key(val)
    if lane == 0:
        fx.ptr_store(key, keys + wave)
    gpu.barrier()
    other = fx.Int32(fx.ptr_load(keys + (wave ^ 1)))
    q, scale = fp8.quant_lanes(val, fx.max(key, other))
    bo.buffer_store(
        q, rsrc(xq, THREADS), tid // 4, cache_modifier=CM_DEV, mask=(tid % 4) == 0
    )
    bo.buffer_store(
        scale.bitcast(fx.Int32),
        rsrc(xs, 4 * BLOCKS),
        tid // fp8.BLOCK,
        cache_modifier=CM_DEV,
        mask=(tid % fp8.BLOCK) == 0,
    )
    # 4 dwords a lane, a block on the lane's 16
    row = fx.Vector(
        bo.buffer_load(rsrc(y, 16 * THREADS), tid * 4, vec_width=4, dtype=T.i32)
    )
    words = [row[d] for d in range(4)]
    q, scale = fp8.quant_words(words, fp8.block_key(words, (1, 2, 4, 8)))
    bo.buffer_store(
        fx.Vector.from_elements(q, fx.Int32).ir_value(),
        rsrc(yq, 8 * THREADS),
        tid * 2,
        cache_modifier=CM_DEV,
    )
    bo.buffer_store(
        scale.bitcast(fx.Int32),
        rsrc(ys, 4 * (THREADS // 16)),
        tid // 16,
        cache_modifier=CM_DEV,
        mask=(tid % 16) == 0,
    )


@fx.struct
class Lds:
    keys: fx.Array[fx.Int32, WAVES, 16]


@flyc.kernel(name=NAME, known_block_size=[THREADS, 1, 1])
def kprobe(x: Int64, xq: Int64, xs: Int64, y: Int64, yq: Int64, ys: Int64):
    lds = fx.SharedAllocator().allocate(Lds).peek()
    _run(fx.thread_idx.x, x, xq, xs, y, yq, ys, lds.keys.ptr)


@flyc.jit
def launch(
    x: Int64,
    xq: Int64,
    xs: Int64,
    y: Int64,
    yq: Int64,
    ys: Int64,
    stream: fx.Stream = fx.Stream(None),
):
    kprobe(x, xq, xs, y, yq, ys).launch(grid=(1,), block=(THREADS,), stream=stream)


launch(0, 0, 0, 0, 0, 0)
print("BUDGET " + json.dumps(layer.assert_resident(launch, NAME)))
print("LDS " + json.dumps(WAVES * 4))
"""


def test_a_workgroup_quantizes_blocks_both_ways_within_the_budget(tmp_path):
    env = dict(os.environ)
    env.update({v: "gfx942" for v in ARCH_ENV})
    env.update(
        COMPILE_ONLY="1",
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "cache"),
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(
            p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p
        ),
    )
    for var in ("SGLANG_AMD_MONO_BLOCKS", "HSA_OVERRIDE_GFX_VERSION"):
        env.pop(var, None)
    probe = tmp_path / "block_quant_probe.py"
    probe.write_text(_PROBE)
    run = subprocess.run(
        [sys.executable, str(probe)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )
    from sgl_amd_mono.common.precompile import llvm_complaints

    log = run.stdout + run.stderr
    assert run.returncode == 0, log[-3000:]
    assert not llvm_complaints(log), llvm_complaints(log)[:4]
    printed = {}
    for word in ("BUDGET ", "LDS "):
        line = [ln for ln in run.stdout.splitlines() if ln.startswith(word)]
        assert line, log[-3000:]
        printed[word] = json.loads(line[-1][len(word) :])
    budget = printed["BUDGET "]
    # the keys' words are all the LDS the hand-over takes, and nothing spills
    assert budget["stack"] == 0, budget
    assert printed["LDS "] <= budget["lds_bytes"] <= 64, budget
