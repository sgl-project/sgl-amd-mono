# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx942 (MI300X, MI325X), TP8: the launches fit a workgroup's 64 KB of
LDS and the 256 vector registers, and the builder refuses a launch that does not fit:
a wider one, and one that runs an indexer over a context past the one ``admission``
admits.

The launches are a layer that reuses the previous top-k and the tail; and a layer
that runs its own indexer over the served 1M-key context: an MoE layer and a dense
layer (layer 0 from the step's tokens, the other two in one runtime, or the three in
one where layer 0 starts from SGLang's embedding rows, ``gfx942/forward.py``). Each is
built at 2, 4 and 8 rows. This file compiles the one of each kind with the least room
left, on either MLA cache (``launch_budget.TIGHTEST``), side by side;
``test/kernels/test_glm53_gfx942_compile.py`` compiles every launch and takes minutes.

A launch keeps nothing on the stack: its code has no instruction that reads or writes
the private segment. The bytes its descriptor reserves there are LLVM's choice, and
are pinned for the FlyDSL releases they were read from.

Compile only (``test/kernels/glm53_gfx942/launch_budget.py``): no GPU is needed, and
this says that the code fits the target, not that it computes the layer.
"""

import re
import sys
from pathlib import Path

import pytest

from sgl_amd_mono.glm53.gfx942 import admission as A
from sgl_amd_mono.glm53.gfx942 import layout as L

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "kernels" / "glm53_gfx942")
)
import launch_budget as B  # noqa: E402


@pytest.mark.parametrize("heads", [8, 16, 32])
def test_split_tiles_are_32_keys_at_every_width(heads):
    # gfx950's 64-key tile alone is 74 KB
    assert {L.sparse_keys_per_task(s, heads) for s in (1, 2, 4, 8, 12, 16)} == {32}


def test_a_sweep_stages_4_rows():
    # the input projection's and the tail's rows in LDS at a time:
    # 48 KB, where gfx950's 8 are 96 KB
    assert L.SAMPLE_ROWS == 4
    assert L.SAMPLE_ROWS * L.HIDDEN * 2 == 48 * 1024


@pytest.mark.parametrize("name", ["layout.py", "kernel.py", "config.py", "tiles.py"])
def test_a_launch_s_layout_reads_no_environment(name):
    # what a width needs is a constant of the layout, not a setting
    assert "environ" not in (Path(L.__file__).parent / name).read_text()


def test_the_tail_stages_half_the_k_of_8_rows():
    # the layout reads the guard's flag bytes, and the guard imports FlyDSL and AITER
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    # past SAMPLE_ROWS rows a workgroup of the tail stages one half of the K of every
    # row, the 48 KB of a sweep, and a tile's two K halves run on two workgroups: the
    # first half's sums cross in a mailbox, a pair an (LM-head row, step row)
    assert 2 * L.SAMPLE_ROWS * (L.HIDDEN // 2) * 2 == 48 * 1024
    vocab = 8 * B.VOCAB_ROWS
    for rows in (2, 4):
        scratch, _ = L.layout(rows, 8, 8, 2048, head_vocab=vocab)
        assert scratch == {"_bytes": 0}
    scratch, peer = L.layout(8, 8, 8, 2048, head_vocab=vocab)
    assert scratch == {"hdq": 0, "_bytes": B.VOCAB_ROWS * 8 * 8}
    assert peer["_logits_stride"] == 8 * vocab * 4


def test_a_selecting_cta_holds_8192_keys():
    # a 1M-key row over gfx950's 64 slices is 16,384 radix keys a CTA, 75 KB with the
    # selection's lists; gfx942 takes up to 128 slices of 8,192
    assert L.INDEX_SEL_SLICES == 128 and L.INDEX_ROUND_SLICES == 64
    assert B.CONTEXT // L.INDEX_SEL_SLICES == 8192
    select = L.paged_select_lds(8192, 64)[3] + 2048
    assert select * 4 < 44 * 1024 < L.paged_select_lds(16384, 64)[3] * 4


def test_a_scoring_cta_copies_4_pages_a_batch():
    # below 4 rows: a page is 64 keys of 128 bytes and their 64 f32 scales
    assert L.INDEX_SCORE_BATCH_PAGES * 64 * (128 + 4) == 33792


def test_the_tightest_launches_are_one_of_each_kind():
    # the kinds a step launches, on either MLA cache
    kinds = list(B.KINDS)
    assert sorted({kind for kind, _ in B.TIGHTEST}) == sorted(kinds)
    assert set(B.TIGHTEST) <= set(B.CELLS)
    # at 8 rows a launch has the least LDS left
    assert {kind for kind, rows in B.TIGHTEST if rows == max(B.WIDTHS)} == set(kinds)


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    """The tightest launch of each kind, compiled once for the module."""
    flydsl = pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    work = tmp_path_factory.mktemp("launches")
    return flydsl.__version__, B.compile_launches(B.TIGHTEST, work)


@pytest.mark.parametrize("kind, rows", B.TIGHTEST)
def test_launch_fits_gfx942(kind, rows, compiled):
    version, results = compiled
    B.assert_fits(kind, rows, results[kind, rows], version)


@pytest.mark.parametrize("kind,rows", [("index", 12), ("shared", 12)])
def test_builder_refuses_a_launch_past_the_lds(kind, rows, tmp_path):
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    rc, out, isa = B.compile_launch(kind, rows, tmp_path)
    assert rc != 0 and isa is None, out[-3000:]
    need = re.search("ValueError: " + B.REFUSED, out)
    assert need and int(need.group(1)) > B.LDS_BYTES, out[-3000:]


def test_the_indexer_launches_build_up_to_the_admitted_context(tmp_path):
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    # what admission admits is what the builder builds: every launch that runs an
    # indexer at the longest admitted context, none a task of keys past it
    assert L.INDEX_MAX_KEYS == B.CONTEXT
    assert A.context_reason(B.CONTEXT) is None and A.context_reason(B.CONTEXT + 1)
    past = B.CONTEXT + L.INDEX_KEYS_PER_TASK
    keys = {
        f"{kind} {rows} {seq}": {**B.key(kind, rows), "index_max_seq": seq}
        for kind, fields in B.KINDS.items()
        if fields.get("with_indexer")
        for rows in B.WIDTHS
        for seq in (B.CONTEXT, past)
    }
    rc, out, said = B.build_only(keys, tmp_path)
    assert rc == 0 and sorted(said) == sorted(keys), out[-3000:]
    for name, what in said.items():
        if name.endswith(f" {B.CONTEXT}"):
            assert what == "builds", (name, what)
        else:
            need = re.fullmatch(B.REFUSED, what)
            assert need and int(need.group(1)) > B.LDS_BYTES, (name, what)
