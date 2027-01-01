# SPDX-License-Identifier: Apache-2.0
"""The host's hold on every buffer of the gfx942 layer launch (``minimax_m31/gfx942/
runner.py``), on CPU.

A kernel reads and writes by its key's shapes, not by the tensors', so a tensor that is
smaller than the key's, off the launch's device or not contiguous must be refused on
the host, before anything is launched.
"""

import importlib.util
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("flydsl", "aiter")),
    reason="needs FlyDSL and AITER",
)

CPU = torch.device("cpu")
BF16 = torch.bfloat16
# the launches a layer is served by, and the stage tests' with both inlets
BUILDS = {
    "moe": dict(oproj="stage", shared="stage", router=True, routed=True),
    "inlets": dict(oproj="in", shared="in", router=True, routed=True),
    "dense": dict(oproj="stage", shared="stage", dense=True),
}


@pytest.fixture(scope="module")
def R():
    """The runner's module, imported for gfx942 (its kernels' helpers emit the
    process's target)."""
    if os.environ.get("SGLANG_AMD_MONO_ARCH") != "gfx942":
        pytest.skip("the launch is built in a gfx942 process (SGLANG_AMD_MONO_ARCH)")
    from sgl_amd_mono.minimax_m31.gfx942 import runner

    return runner


def _key(kind, rows=8):
    from sgl_amd_mono.minimax_m31.gfx942.layout import LayerBuild

    return LayerBuild(rows=rows, **BUILDS[kind])


def _weights(R, key, short=None):
    """A layer's weights of the bytes ``key`` reads (untouched memory); ``short``:
    the one that is a byte smaller."""
    from sgl_amd_mono.minimax_m31.gfx942.layer import SHARED_WEIGHTS, WEIGHTS

    need = R.weight_bytes(key)
    return SimpleNamespace(
        **{
            name: torch.empty(need.get(name, 16) - (name == short), dtype=torch.uint8)
            for name in WEIGHTS + SHARED_WEIGHTS
        }
    )


def _table(R, key, **kw):
    return R.weight_table(_weights(R, key, **kw), CPU, key.shared == "stage")


def _step(key):
    """A step's tensors as ``LayerRunner.__call__`` takes them."""
    from sgl_amd_mono.minimax_m31.gfx942.layout import ATTN_K, HIDDEN

    s = key.rows
    step = {
        "attn": torch.zeros(s, HIDDEN if key.oproj == "in" else ATTN_K, dtype=BF16),
        "residual": torch.zeros(s, HIDDEN, dtype=BF16),
        "slots": torch.arange(s),
    }
    if key.shared == "in":
        step["shared_in"] = torch.zeros(s, HIDDEN, dtype=BF16)
    return step


def _strided(t):
    """``t``'s shape and type, not contiguous."""
    wide = torch.zeros((2 * t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype)
    out = wide[::2]
    assert out.shape == t.shape and not out.is_contiguous()
    return out


@pytest.mark.parametrize("kind", list(BUILDS))
def test_a_launch_is_refused_a_weight_a_byte_short(R, kind):
    key = _key(kind)
    staged = key.shared == "stage"
    # the key's own sizes pass, when the table is built and when a launch is given it
    table = R.weight_table(_weights(R, key), CPU, staged, (key,))
    R.hold_weights(key, R.held_bytes(table))
    for name in R.weight_bytes(key):
        short = _weights(R, key, short=name)
        with pytest.raises(ValueError, match=f"bytes of {name}, which holds"):
            R.weight_table(short, CPU, staged, (key,))
        # built without the key: refused when a launch of the key is given it
        table = R.weight_table(short, CPU, staged)
        with pytest.raises(ValueError, match=f"bytes of {name}, which holds"):
            R.hold_weights(key, R.held_bytes(table))


def test_a_dense_launch_is_refused_the_shared_experts_weights(R):
    moe, dense = _key("moe"), _key("dense")
    table = _table(R, moe)
    R.hold_weights(moe, R.held_bytes(table))
    # the dense MLP is [6144, 6144] and [6144, 3072], the shared expert's a quarter
    with pytest.raises(ValueError, match="_dense reads 37748736 bytes of wsu"):
        R.hold_weights(dense, R.held_bytes(table))


def test_a_launch_is_refused_addresses_no_table_holds(R):
    key = _key("moe")
    table = _table(R, key)
    for other in (table.clone(), torch.zeros_like(table)):
        assert R.held_bytes(other) is None
        with pytest.raises(ValueError, match="not a table weight_table built"):
            R.hold_weights(key, R.held_bytes(other))
        with pytest.raises(ValueError, match="not a table weight_table built"):
            R.hold_step(key, CPU, wtab=other, **_step(key))


def test_a_table_is_forgotten_with_its_tensor(R):
    table = _table(R, _key("inlets"))
    at = id(table)
    assert at in R._HELD and R.held_bytes(table) is R._HELD[at][1]
    del table
    assert at not in R._HELD


def test_a_weight_off_the_tables_device_is_refused(R):
    key = _key("inlets")
    with pytest.raises(ValueError, match="norm_w is on cpu: a launch reads it on cuda"):
        R.weight_table(_weights(R, key), torch.device("cuda", 0), False)


@pytest.mark.parametrize("kind", list(BUILDS))
@pytest.mark.parametrize("rows", (8, 32))
def test_a_step_is_refused_tensors_that_are_not_the_keys(R, kind, rows):
    key = _key(kind, rows)
    table = _table(R, key)
    good = _step(key)
    R.hold_step(key, CPU, wtab=table, **good)
    wrong = []
    for name, t in good.items():
        if name == "slots":
            wrong += [(name, t[:-1]), (name, t.to(torch.int32)), (name, _strided(t))]
        else:
            wrong += [
                (name, t[:-1]),  # another width's rows
                (name, t[:, :-1].contiguous()),
                (name, t.float()),
                (name, _strided(t)),
                (name, None),
            ]
    for name, t in wrong:
        with pytest.raises(ValueError):
            R.hold_step(key, CPU, wtab=table, **{**good, name: t})
    # a tensor off the launch's device
    with pytest.raises(ValueError, match="on cuda:0"):
        R.hold_step(key, torch.device("cuda", 0), wtab=table, **good)
    if key.shared == "stage":
        # a table that ends before the shared expert's weights
        short = R.weight_table(_weights(R, key), CPU, False)
        with pytest.raises(ValueError, match="bytes of wtab"):
            R.hold_step(key, CPU, wtab=short, **good)


def test_a_runner_is_refused_what_is_not_a_ranks(R):
    # held before anything is allocated or compiled, so on CPU: the rank, the peers'
    # addresses, the epoch block and, when the caller says it, the peer buffer's size
    from sgl_amd_mono.minimax_m31.gfx942 import layout
    from sgl_amd_mono.minimax_m31.gfx942.layer import EPOCH_WORDS

    peers = torch.zeros(4, dtype=torch.int64)
    need = layout.peer_bytes(4)

    def build(**changed):
        args = dict(tp=4, rank=0, sym=0x1000, peers=peers, device=CPU, widths=(8,))
        return R.LayerRunner(**{**args, "sym_bytes": need, **changed})

    with pytest.raises(ValueError, match=f"the peer buffer holds {need - 1} bytes"):
        build(sym_bytes=need - 1)
    with pytest.raises(ValueError, match="the peer buffer holds 16 bytes"):
        build(sym_bytes=16)
    for rank in (-1, 4):
        with pytest.raises(ValueError, match=f"rank {rank} of 4"):
            build(rank=rank)
    with pytest.raises(ValueError, match="peers is torch.int32"):
        build(peers=peers.int())
    with pytest.raises(ValueError, match="bytes of peers"):
        build(peers=peers[:3])
    with pytest.raises(ValueError, match="epoch torch.int64"):
        build(epoch=torch.zeros(EPOCH_WORDS, dtype=torch.int64))
    with pytest.raises(ValueError, match="bytes of epoch"):
        build(epoch=torch.zeros(EPOCH_WORDS - 1, dtype=torch.int32))


def test_a_key_of_more_ctas_than_the_epoch_block_has_marks_is_refused(R):
    # Every CTA stores its mark in the epoch block, past the guard's words
    # (``layer.finish``). The block is EPOCH_WORDS long whatever a key's grid, and
    # a runner's is held to no more: a key of more CTAs than the block has marks is
    # refused where it is made, and the largest grid's marks end with the block.
    from sgl_amd_mono.common.epoch import EPOCH_MARKS
    from sgl_amd_mono.common.plan import THREADS
    from sgl_amd_mono.minimax_m31.gfx942 import layout

    build = BUILDS["moe"]
    block = R.buffer_bytes(_key("moe"))["epoch"]
    assert block == (EPOCH_MARKS + layout.GRID) * 4
    for grid in (layout.SEAM_TASKS, layout.GRID):
        key = layout.LayerBuild(rows=8, grid=grid, **build)
        assert (EPOCH_MARKS + key.grid) * 4 <= R.buffer_bytes(key)["epoch"] == block
    assert layout.GRID < THREADS
    for grid in (layout.GRID + 1, THREADS):
        with pytest.raises(AssertionError, match=f"a grid of {grid} CTAs"):
            layout.LayerBuild(rows=8, grid=grid, **build)


@pytest.mark.parametrize("kind", list(BUILDS))
def test_the_buffers_are_the_launchs_parameters(R, kind):
    from sgl_amd_mono.minimax_m31.gfx942 import layout
    from sgl_amd_mono.minimax_m31.gfx942.layer import (
        EPOCH_WORDS,
        SHARED_WEIGHTS,
        STEP_ARGS,
        WEIGHTS,
    )

    for rows in layout.WIDTHS:
        key = _key(kind, rows)
        need = R.buffer_bytes(key)
        unread = set() if key.shared == "in" else {"shared_in"}
        assert set(need) == (set(STEP_ARGS) - unread) | {
            "wtab",
            "scratch",
            "sym",
            "peers",
            "epoch",
        }
        row = rows * layout.HIDDEN * 2
        assert need["res_in"] == need["res_out"] == need["out"] == row
        assert need["attn"] == (row if key.oproj == "in" else rows * 2048 * 2)
        assert need["slots"] == rows * 8 and need["peers"] == key.tp * 8
        entries = len(WEIGHTS) + (len(SHARED_WEIGHTS) if key.shared == "stage" else 0)
        assert need["wtab"] == entries * 8 and need["epoch"] == EPOCH_WORDS * 4
        assert need["scratch"] == layout.scratch_bytes(key)
        assert need["sym"] == layout.peer_bytes(key.tp)
    # every weight a key reads is an entry of its table
    table = WEIGHTS + (SHARED_WEIGHTS if _key(kind).shared == "stage" else ())
    assert set(R.weight_bytes(_key(kind))) <= set(table)


@pytest.mark.parametrize("kind", ["moe", "inlets"])
def test_mid_is_as_long_as_its_descriptor_and_y_starts_at_its_end(R, kind):
    # A slot's columns without a row store and load MID from ``mid``'s end on,
    # through a descriptor of TOPK * rows * INTER * 2 bytes (stages/experts.py):
    # the region has to be exactly that long, and ``y`` is what follows it.
    from sgl_amd_mono.minimax_m31.gfx942 import layout
    from sgl_amd_mono.minimax_m31.gfx942.stages.experts import MID_WORDS

    for rows in layout.WIDTHS:
        regions = layout.scratch_layout(_key(kind, rows))
        start, nbytes = regions["mid"]
        assert nbytes == layout.TOPK * rows * layout.INTER * 2
        assert nbytes == layout.TOPK * rows * MID_WORDS * 4 and nbytes % 256 == 0
        assert regions["y"][0] == start + nbytes
