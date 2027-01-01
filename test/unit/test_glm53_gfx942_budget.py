# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx942 (MI300X, MI325X), TP8: the launches fit a workgroup's 64 KB of
LDS and the 256 vector registers, and the builder refuses a launch that does not fit:
a rank's at TP4, and one that runs an indexer over a context past the one
``admission`` admits.

The launches are a layer that reuses the previous top-k and the tail; and a layer
that runs its own indexer over the served 1M-key context: an MoE layer and a dense
layer (layer 0 from the step's tokens, the other two in one runtime, or the three in
one where layer 0 starts from SGLang's embedding rows, ``gfx942/forward.py``). Each is
built at 2, 4, 8, 12 and 16 rows. This file compiles the one of each kind with the
least room left up to 8 rows, on either MLA cache (``launch_budget.TIGHTEST``), side
by side; ``test/kernels/test_glm53_gfx942_compile.py`` compiles every launch and takes
minutes.

Above 8 rows a launch's MoE takes another path (``launch_budget.WIDER``): every kind
at 12 and at 16 rows. At 16 a launch that runs an indexer packs its arena, which the
MoE one needs to fit. Each kind's launches at both (``TIGHTEST_WIDE``) are compiled
here as well, and held to the LDS they take (``WIDE_LDS``).

A launch keeps nothing on the stack: its code has no instruction that reads or writes
the private segment, but the tail's past 8 rows, whose instructions on it are held to
the count read from its code (``STACK_USES``; under a FlyDSL release not listed, to
the most a listed one has). The bytes a launch's descriptor reserves there are LLVM's
choice, and are pinned for the FlyDSL releases they were read from.

A launch that splits its rows among the ranks for index scoring (one that runs an
indexer, from ``layout.INDEX_RANK_ROWS`` rows) pushes each of its rows' lists to the
other ranks, and the stores a pushing lane's code has for a part of a list follow one
another: a load from memory or a wait for one between two of them is read from its
assembly (``launch_budget.pushed_together``).

Compile only (``test/kernels/glm53_gfx942/launch_budget.py``): no GPU is needed, and
this says that the code fits the target, not that it computes the layer.
"""

import re
import sys
from pathlib import Path

import pytest

from sgl_amd_mono.glm53.config import HF_CONFIG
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
    # past twice SAMPLE_ROWS rows the tail runs its tiles once for each SAMPLE_ROWS
    # rows, a tile's K on one workgroup: no sums cross
    for rows in (12, 16):
        scratch, peer = L.layout(rows, 8, 8, 2048, head_vocab=vocab)
        assert scratch == {"_bytes": 0}
        assert peer["_logits_stride"] == rows * vocab * 4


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
    # up to 8 rows a launch has the least LDS left at 8
    assert {kind for kind, rows in B.TIGHTEST if rows == 8} == set(kinds)
    # above 8 rows: every kind at 12 and at 16 rows, the spec's two widest
    assert set(B.TIGHTEST_WIDE) <= set(B.CELLS)
    assert B.WIDTHS == A.WIDTHS and set(B.WIDER) < set(A.WIDTHS)
    assert not set(B.TIGHTEST_WIDE) & set(B.TIGHTEST)
    assert sorted(B.WIDER) == [12, 16]
    wide = {(kind, rows) for rows in B.WIDER for kind in kinds}
    assert set(B.TIGHTEST + B.TIGHTEST_WIDE) >= wide
    assert {rows for _, rows in B.TIGHTEST_WIDE} == {12, 16}


def _assembly(lds: int, registers: int, stack: int, uses: int) -> str:
    """What ``assert_fits`` reads of a launch's assembly: the target, the highest vector
    register the code names, its instructions on the stack, the descriptor's sizes."""
    lines = [
        '\t.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx942"',
        f"\tv_mov_b32_e32 v{registers - 1}, 0",
        *["\tscratch_store_dword off, v0, s32"] * uses,
        f"\t.amdhsa_group_segment_fixed_size {lds}",
        f"\t.amdhsa_private_segment_fixed_size {stack}",
        f"\t.amdhsa_next_free_vgpr {registers}",
    ]
    return "\n".join(lines)


# a FlyDSL release whose stack sizes and instruction counts are not listed
UNLISTED = "9.9.9"


@pytest.mark.parametrize("rows", sorted(B.WIDER))
@pytest.mark.parametrize("kind", ["shared", "index"])
def test_a_launch_above_8_rows_is_held_to_the_lds_it_takes(kind, rows):
    # a launch above 8 rows takes no more LDS than listed: what one reserves and does
    # not use is room the next change needs
    most = B.WIDE_LDS[rows][bool(B.KINDS[kind].get("with_indexer"))]
    assert most <= B.LDS_BYTES
    B.assert_fits(kind, rows, (0, "", _assembly(most, 240, 0, 0)), UNLISTED)
    with pytest.raises(AssertionError, match="WIDE_LDS"):
        B.assert_fits(kind, rows, (0, "", _assembly(most + 8, 240, 0, 0)), UNLISTED)


@pytest.mark.parametrize("kind, rows", sorted(B.STACK_USERS))
def test_the_tail_s_stack_use_is_held_under_any_flydsl_release(kind, rows):
    assert UNLISTED not in B.STACK_USES and UNLISTED not in B.STACK_BYTES
    lds = B.WIDE_LDS[rows][0]
    # a listed release: the count read from its code
    for release, uses in B.STACK_USES.items():
        stack, most = B.STACK_BYTES[release][kind, rows], uses[kind, rows]
        B.assert_fits(kind, rows, (0, "", _assembly(lds, 256, stack, most)), release)
        with pytest.raises(AssertionError, match="STACK_USES"):
            more = _assembly(lds, 256, stack, most + 1)
            B.assert_fits(kind, rows, (0, "", more), release)
    # a release not listed: the most a listed one has
    most = max(uses[kind, rows] for uses in B.STACK_USES.values())
    with pytest.warns(UserWarning, match="not pinned"):
        B.assert_fits(kind, rows, (0, "", _assembly(lds, 256, 24, most)), UNLISTED)
    with pytest.raises(AssertionError, match="STACK_USES"):
        B.assert_fits(kind, rows, (0, "", _assembly(lds, 256, 24, most + 1)), UNLISTED)


def _push(between: str = "") -> str:
    """The stores a pushing lane's code has for a part of a list, as its assembly has
    them: each on places read from LDS, a two-place store and the one-place store
    beside it in turn; ``between``, an instruction ahead of every store but the
    first."""
    lines = ["\ts_waitcnt vmcnt(0)"]
    for j in range(B.PUSH_STORES):
        width = 4 if j % 2 == 0 else 2
        lines += [
            f"\tds_read_b32 v4, v91 offset:{96 + 256 * j}",
            "\ts_waitcnt lgkmcnt(0)",
            *([f"\t{between}"] if between and j else []),
            f"\tbuffer_store_dwordx{width} v[4:7], v2, s[8:11], 0 offen sc0 sc1",  # codespell:ignore offen
        ]
    return "\n".join(lines)


def test_a_pushed_list_s_stores_are_read_from_the_assembly():
    # the launches that split their rows: the ones that run an indexer, from the
    # layout's rows on
    assert B.SPLIT_ROWS == L.INDEX_RANK_ROWS
    split = [cell for cell in B.CELLS if B.splits(*cell)]
    assert {rows for _, rows in split} == {r for r in B.WIDTHS if r >= B.SPLIT_ROWS}
    assert {kind for kind, _ in split} == {
        kind for kind, fields in B.KINDS.items() if fields.get("with_indexer")
    }
    # the stores of a lane's code for a part: a wave's lanes hold 128 places, two a
    # lane, and a one-place store stands beside each two-place one (a lane runs one
    # of the two)
    part = HF_CONFIG["index_topk"] // L.INDEX_PUSH_PARTS
    assert B.PUSH_STORES == 2 * (part // 128)
    together = (0, "", _push())
    assert B.pushed_together(together[2]) == B.PUSH_STORES
    B.assert_pushes_together("index", 4, together)
    # a load or a wait on memory between two of them: they go out one by one
    for between in (
        "s_waitcnt vmcnt(0)",
        "s_waitcnt vmcnt(1) lgkmcnt(0)",
        "buffer_load_dwordx2 v[6:7], v3, s[4:7], 0 offen sc1",  # codespell:ignore offen
        "global_load_dwordx2 v[6:7], v[8:9], off sc1",
    ):
        apart = (0, "", _push(between))
        assert B.pushed_together(apart[2]) == 1, between
        with pytest.raises(AssertionError, match="without a load or a wait"):
            B.assert_pushes_together("index", 4, apart)


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    """The tightest launch of each kind, and of the wider ones, compiled once for
    the module."""
    flydsl = pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    work = tmp_path_factory.mktemp("launches")
    return flydsl.__version__, B.compile_launches(B.TIGHTEST + B.TIGHTEST_WIDE, work)


@pytest.mark.parametrize("kind, rows", B.TIGHTEST + B.TIGHTEST_WIDE)
def test_launch_fits_gfx942(kind, rows, compiled):
    version, results = compiled
    B.assert_fits(kind, rows, results[kind, rows], version)


@pytest.mark.parametrize(
    "kind, rows", [c for c in B.TIGHTEST + B.TIGHTEST_WIDE if B.splits(*c)]
)
def test_a_split_launch_pushes_a_list_s_stores_together(kind, rows, compiled):
    _, results = compiled
    B.assert_pushes_together(kind, rows, results[kind, rows])


@pytest.mark.parametrize("kind,rows", [("shared", 8), ("index", 4), ("index", 16)])
def test_builder_refuses_a_launch_past_the_lds(kind, rows, tmp_path):
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    # a rank's launch at TP4, with 16 heads and twice the intermediates, is past the
    # LDS: ``admission.TP_SIZES`` has TP8 alone
    name = f"{kind} {rows} at TP4"
    rc, out, said = B.build_only({name: {**B.key(kind, rows), "tp": 4}}, tmp_path)
    assert rc == 0 and list(said) == [name], out[-3000:]
    need = re.fullmatch(B.REFUSED, said[name])
    assert need and int(need.group(1)) > B.LDS_BYTES, said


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
