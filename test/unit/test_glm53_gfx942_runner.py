# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx942: what the host runner refuses before a launch
(``sgl_amd_mono/glm53/gfx942/runner.py``), on CPU with a stand-in runtime whose
dispatch records its call. An op takes only the weights its runtime's launch was
built for. A launch takes its rows, its step's tables and its layer's caches only in
the shape, type and layout the kernel reads, and refuses any other before it
dispatches; the tail's launch likewise. The step rows the spec allocates pass at
every width a launch is built for. And what a key's launch is built with: every
field of the key and the formats of the FP8 checkpoint as SGLang serves it, as
``build_launch`` hands them to the kernel builder, here a stand-in that records."""

import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_amd_mono.glm53 import spec
from sgl_amd_mono.glm53.gfx942 import admission, runner
from sgl_amd_mono.glm53.gfx942.config import FP8_DTYPE, HIDDEN

W = 4
VOCAB_ROWS = 16
FP8 = getattr(torch, FP8_DTYPE)
BF16 = torch.bfloat16
PAGE = (runner.INDEX_PAGE_TOKENS, runner.INDEX_DIM + 4)


def _runtime(**build):
    """A stand-in ``Glm53Runtime`` of a launch (``W`` rows unless ``rows`` says): what
    an op reads of it, and a dispatch that records its arguments."""
    key = dict(
        rows=W,
        tp=8,
        launches_per_step=1,
        with_indexer=False,
        index_max_seq=0,
        fp8_shuffled=True,
    )
    key = runner.Glm53Build(**{**key, **build})
    if key.head:
        outs = [
            torch.empty(key.rows, key.vocab_rows * key.tp),
            torch.empty(key.rows, HIDDEN).to(BF16),
        ]
    else:
        outs = [torch.empty(key.rows, HIDDEN, dtype=BF16) for _ in range(2)]
    calls = []
    return SimpleNamespace(
        key=key,
        width=key.rows,
        rank=3,
        kv_dtype=FP8 if key.kv_fp8 else BF16,
        outs=outs,
        calls=calls,
        dispatch=lambda *args: calls.append(args),
        scratch=torch.zeros(256, dtype=torch.uint8),
        peer=SimpleNamespace(local=7, addresses=torch.zeros(8, dtype=torch.int64)),
        epoch=torch.zeros(8, dtype=torch.int32),
    )


def _weights(**kw):
    flags = ("shuffled", "index", "keep", "dense", "mxfp4")
    tensors = [n for n in runner.Glm53Weights.__struct_fields__ if n not in flags]
    return runner.Glm53Weights(
        **{name: torch.zeros(4) for name in tensors}, **{"shuffled": True, **kw}
    )


def _step(**kw):
    step = dict(
        positions=torch.arange(W, dtype=torch.int64),
        slots=torch.arange(W, dtype=torch.int64),
        indptr=torch.zeros(W + 1, dtype=torch.int32),
        req_ids=torch.arange(W, dtype=torch.int32),
        page_table=torch.zeros(W, 3, dtype=torch.int32),
        topk=torch.zeros(runner.topk_entries(W), dtype=torch.int32),
    )
    return runner.Glm53Step(**{**step, **kw})


def _rows(width=W):
    return torch.zeros(width, HIDDEN, dtype=BF16)


def _kv(dtype=BF16, row=runner.KV_ROW):
    if dtype is BF16:
        return torch.zeros(5, row, dtype=BF16)
    return torch.zeros(5, row, dtype=torch.uint8).view(dtype)


def _index_pages(pages=2):
    return torch.zeros(pages, *PAGE, dtype=torch.uint8)


def _launch(op, h, step, kv, idx=None):
    cos, sin = torch.zeros(8, 32, dtype=BF16), torch.zeros(8, 32, dtype=BF16)
    with mock.patch.object(torch.cuda, "current_stream", lambda: 0):
        return op.launch(h, runner.Glm53Caches(kv=kv, idx=idx), cos, sin, step)


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_a_launch_dispatches_once_and_writes_its_layers_buffer(layer):
    rt = _runtime()
    op = runner.Glm53LayerOp(rt, _weights(), layer)
    h, step, kv = _rows(), _step(), _kv()
    out = _launch(op, h, step, kv)
    # two buffers, by layer parity: a layer never writes what it reads
    assert out is rt.outs[layer % 2]
    (args,) = rt.calls
    read = (h, out, step.positions, step.slots, step.indptr, step.req_ids, kv)
    assert {t.data_ptr() for t in (*read, step.page_table, step.topk)} <= set(args)
    # the rank, the layer's ordinal among its kind's and the page table's row stride
    assert args[-4:-1] == (rt.rank, layer, 3)


def _spec_steps(widths):
    """The step rows ``spec._Built`` allocates for launches of these widths."""
    lp = SimpleNamespace(_get_logits=None)
    lm = SimpleNamespace(model=SimpleNamespace(layers=[]), logits_processor=lp)
    runtimes = {(width, "shared"): None for width in widths}
    return spec._Built(lm, {}, runtimes, {}, None, None, "cpu", context_len=4096).steps


@pytest.mark.parametrize("width", admission.WIDTHS)
def test_a_launch_takes_the_step_the_spec_allocates(width):
    # what the spec allocates for a width is what that width's launch checks
    step = _spec_steps(admission.WIDTHS)[width]
    rt = _runtime(rows=width)
    op = runner.Glm53LayerOp(rt, _weights(), 0)
    _launch(op, _rows(width), step, _kv())
    assert len(rt.calls) == 1
    # one count of entries, where the buffer is allocated and where it is checked
    assert step.topk.shape == (runner.topk_entries(width),)


def test_an_indexer_launch_reads_the_index_cache_and_its_pointer_table():
    rt = _runtime(with_indexer=True, index_max_seq=8192)
    table = torch.zeros(4, dtype=torch.int64)
    op = runner.Glm53LayerOp(rt, _weights(index=table), 0)
    idx = _index_pages()
    _launch(op, _rows(), _step(), _kv(), idx)
    (args,) = rt.calls
    assert idx.data_ptr() in args and table.data_ptr() in args


def test_a_launch_from_the_tokens_takes_their_ids():
    rt = _runtime(tokens=True)
    op = runner.Glm53LayerOp(rt, _weights(), 0)
    for bad in (_rows(), torch.zeros(W, dtype=torch.int64)):
        with pytest.raises(ValueError, match="token ids"):
            _launch(op, bad, _step(), _kv())
    assert rt.calls == []
    _launch(op, torch.zeros(W, dtype=torch.int32), _step(), _kv())
    assert len(rt.calls) == 1


def test_an_fp8_launch_takes_the_fp8_mla_cache():
    rt = _runtime(kv_fp8=True)
    op = runner.Glm53LayerOp(rt, _weights(), 0)
    with pytest.raises(ValueError, match="MLA cache"):
        _launch(op, _rows(), _step(), _kv())
    assert rt.calls == []
    _launch(op, _rows(), _step(), _kv(FP8))
    assert len(rt.calls) == 1


WIDE_KV = torch.zeros(5, 2 * runner.KV_ROW, dtype=BF16)
TOPK_ENTRY = torch.zeros(1, dtype=torch.int32)
TOPK_PAIRS = torch.zeros(2 * runner.topk_entries(W), dtype=torch.int32)
REFUSED = {
    # the rows
    "h of another width": (dict(h=torch.zeros(W + 1, HIDDEN, dtype=BF16)), "needs h"),
    "h in f32": (dict(h=torch.zeros(W, HIDDEN)), "needs h"),
    "h not contiguous": (dict(h=torch.zeros(HIDDEN, W, dtype=BF16).t()), "needs h"),
    # the step's tables
    "int32 positions": (
        dict(step=dict(positions=torch.arange(W, dtype=torch.int32))),
        "positions",
    ),
    "int32 slots": (dict(step=dict(slots=torch.arange(W, dtype=torch.int32))), "slots"),
    "an indptr of W entries": (
        dict(step=dict(indptr=torch.zeros(W, dtype=torch.int32))),
        "indptr",
    ),
    "int64 req_ids": (
        dict(step=dict(req_ids=torch.arange(W, dtype=torch.int64))),
        "req_ids",
    ),
    # the top-k buffer: contiguous int32 [W * 2048 + 1], as the spec allocates it
    "an int64 top-k buffer": (
        dict(step=dict(topk=torch.zeros(runner.topk_entries(W), dtype=torch.int64))),
        "needs top-k",
    ),
    "the top-k layout of W x 2048 entries": (
        dict(step=dict(topk=torch.zeros(W * runner.TOPK, dtype=torch.int32))),
        "needs top-k",
    ),
    "an expanded top-k buffer": (
        dict(step=dict(topk=TOPK_ENTRY.expand(runner.topk_entries(W)))),
        "needs top-k",
    ),
    "a strided top-k buffer": (
        dict(step=dict(topk=TOPK_PAIRS[::2])),
        "needs top-k",
    ),
    "an int64 page table": (
        dict(step=dict(page_table=torch.zeros(W, 3, dtype=torch.int64))),
        "page table",
    ),
    "a page table of strided rows": (
        dict(step=dict(page_table=torch.zeros(W, 6, dtype=torch.int32)[:, ::2])),
        "page table",
    ),
    "a page table of one dimension": (
        dict(step=dict(page_table=torch.zeros(W, dtype=torch.int32))),
        "page table",
    ),
    # the MLA cache: bf16 [slots, 576] for a bf16 launch
    "an FP8 MLA cache": (dict(kv=_kv(FP8)), "MLA cache"),
    "an MLA cache of wider rows": (dict(kv=_kv(row=runner.KV_ROW + 64)), "MLA cache"),
    "an MLA cache of strided rows": (dict(kv=WIDE_KV[:, ::2]), "MLA cache"),
    "an MLA cache of three dimensions": (
        dict(kv=torch.zeros(5, 1, runner.KV_ROW, dtype=BF16)),
        "MLA cache",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_launch_refuses_before_it_dispatches(name):
    bad, said = REFUSED[name]
    rt = _runtime()
    op = runner.Glm53LayerOp(rt, _weights(), 0)
    args = dict(h=_rows(), step={}, kv=_kv())
    args.update(bad)
    with pytest.raises(ValueError, match=said):
        _launch(op, args["h"], _step(**args["step"]), args["kv"])
    assert rt.calls == []


INDEX_REFUSED = {
    "no index cache": None,
    "an int8 index cache": torch.zeros(2, *PAGE, dtype=torch.int8),
    "pages without their scales": torch.zeros(2, PAGE[0], PAGE[1] - 4).to(torch.uint8),
    "pages of 32 tokens": torch.zeros(2, PAGE[0] // 2, PAGE[1], dtype=torch.uint8),
    "strided pages": _index_pages(4)[::2],
}


@pytest.mark.parametrize("name", INDEX_REFUSED)
def test_an_indexer_launch_refuses_an_index_cache_that_is_not_sglangs_pages(name):
    rt = _runtime(with_indexer=True, index_max_seq=8192)
    op = runner.Glm53LayerOp(rt, _weights(index=torch.zeros(4)), 0)
    with pytest.raises(ValueError, match="index cache"):
        _launch(op, _rows(), _step(), _kv(), INDEX_REFUSED[name])
    assert rt.calls == []


@pytest.mark.parametrize(
    "build, weights, said",
    [
        (dict(), dict(index=torch.zeros(4)), "indexer"),
        (dict(with_indexer=True, index_max_seq=8192), dict(), "indexer"),
        (dict(dense=3), dict(), "dense slices"),
        (dict(), dict(dense=3), "dense slices"),
        (dict(mxfp4=True), dict(), "mxfp4"),
        (dict(), dict(mxfp4=True), "mxfp4"),
        (dict(fp8_shuffled=False), dict(), "shuffled"),
        (dict(), dict(shuffled=False), "shuffled"),
    ],
)
def test_an_op_takes_only_the_weights_of_its_runtimes_launch(build, weights, said):
    with pytest.raises(ValueError, match=said):
        runner.Glm53LayerOp(_runtime(**build), _weights(**weights), 0)


def test_an_op_keeps_its_ordinal_and_its_pointer_table():
    table = torch.zeros(4)
    rt = _runtime(with_indexer=True, index_max_seq=8192, dense=3)
    op = runner.Glm53LayerOp(rt, _weights(index=table, dense=3), 5)
    assert op.layer == 5 and op.index is table


def _head_weights(**kw):
    weights = dict(
        g_norm=torch.zeros(HIDDEN, dtype=BF16),
        w_head=torch.zeros(VOCAB_ROWS, HIDDEN, dtype=BF16),
    )
    return runner.Glm53HeadWeights(**{**weights, **kw})


@pytest.mark.parametrize(
    "weights, said",
    [
        (dict(g_norm=torch.zeros(HIDDEN)), "final norm"),
        (dict(g_norm=torch.zeros(HIDDEN + 1, dtype=BF16)), "final norm"),
        (dict(w_head=torch.zeros(VOCAB_ROWS, HIDDEN)), "LM head"),
        (dict(w_head=torch.zeros(VOCAB_ROWS + 1, HIDDEN, dtype=BF16)), "LM head"),
    ],
)
def test_the_tail_takes_the_final_norm_and_its_ranks_rows_of_the_lm_head(weights, said):
    rt = _runtime(head=True, vocab_rows=VOCAB_ROWS)
    with pytest.raises(ValueError, match=said):
        runner.Glm53HeadOp(rt, _head_weights(**weights))


def test_the_tail_runs_on_a_tail_runtime_alone():
    with pytest.raises(ValueError, match="head runtime"):
        runner.Glm53HeadOp(_runtime(), _head_weights())


def test_the_tail_refuses_rows_that_are_not_its_launchs_before_it_dispatches():
    rt = _runtime(head=True, vocab_rows=VOCAB_ROWS)
    op = runner.Glm53HeadOp(rt, _head_weights())
    with mock.patch.object(torch.cuda, "current_stream", lambda: 0):
        for bad in (torch.zeros(W + 1, HIDDEN, dtype=BF16), torch.zeros(W, HIDDEN)):
            with pytest.raises(ValueError, match="needs x"):
                op.launch(bad)
        assert rt.calls == []
        x = _rows()
        logits, normed = op.launch(x)
    # the gathered f32 logits, then the final norm's rows
    assert logits is rt.outs[0] and normed is rt.outs[1]
    (args,) = rt.calls
    read = (x, logits, normed, op.w.g_norm, op.w.w_head)
    assert {t.data_ptr() for t in read} <= set(args)


KERNEL = "sgl_amd_mono.glm53.gfx942.kernel"


def _built(monkeypatch, **build):
    """What ``build_launch`` hands the kernel builder for ``_runtime``'s key with
    ``build``: its positional arguments and its keywords. The kernel module is a
    stand-in whose builder records its call, so no kernel is traced and neither
    FlyDSL nor AITER is imported."""
    calls = []

    def build_glm5_monokernel(*args, **kwargs):
        calls.append((args, kwargs))
        return "launch"

    kernel = ModuleType(KERNEL)
    kernel.build_glm5_monokernel = build_glm5_monokernel
    # build_launch imports the builder where it builds: it finds this module
    monkeypatch.setitem(sys.modules, KERNEL, kernel)
    assert runner.build_launch(_runtime(**build).key) == "launch"
    ((args, kwargs),) = calls
    return args, kwargs


def test_a_launch_is_built_with_its_keys_fields_and_the_fp8_formats(monkeypatch):
    # an FP8 layer's key with each field off its default and no two alike: one that
    # is dropped, fixed or taken from another shows in what the builder is handed
    args, built = _built(
        monkeypatch,
        launches_per_step=57,
        with_indexer=True,
        index_max_seq=8192,
        kv_fp8=True,
        fault_site=3,
        fault_after=5,
        stop=False,
        dense=6,
        tokens=True,
        vocab_rows=VOCAB_ROWS,
    )
    # the rows, this rank's heads (the checkpoint's 64 at TP8), the TP size and the
    # 2048 keys a row attends
    assert args == (W, 8, 8, 2048)
    assert built == dict(
        launches_per_step=57,
        with_indexer=True,
        index_max_seq=8192,
        # the FP8 checkpoint as SGLang serves it: block-128 attention weights, and
        # the MLA cache in AITER's layout, E4M3 for this key
        attention_weight="fp8_block128",
        kv_cache_layout="atom",
        kv_cache_dtype="fp8",
        # this rank's intermediates (the checkpoint's 2048 at TP8), and W_UV's scale
        # blocks of 128 rows
        inter=256,
        output_heads=8,
        uv_scale_rows=128,
        # SGLang's index cache, which a launch that runs the indexer reads: pages of
        # 64 tokens, a token's 128 key bytes in (16, 16) tiles and its f32 scale
        index_paged=True,
        index_block_size=64,
        index_block_bytes=64 * (128 + 4),
        index_shuffled=True,
        fp8_shuffled=True,
        fault_site=3,
        fault_after=5,
        stop=False,
        dense_experts=6,
        tokens=True,
        vocab_rows=VOCAB_ROWS,
        tail=False,
        # block-FP8 experts
        expert_mxfp4=False,
        atom_experts=False,
        native_fp4_mfma=False,
        act_fp4=False,
    )


def test_a_launch_without_an_indexer_is_built_to_read_no_index_cache(monkeypatch):
    # _runtime's own key: no indexer, and a bf16 MLA cache
    _, built = _built(monkeypatch)
    for name in ("with_indexer", "index_paged", "index_shuffled"):
        assert built[name] is False
    assert built["kv_cache_dtype"] == "bf16"


def test_the_tails_launch_is_built_on_its_ranks_lm_head_rows(monkeypatch):
    _, built = _built(monkeypatch, head=True, vocab_rows=VOCAB_ROWS)
    assert built["tail"] is True and built["vocab_rows"] == VOCAB_ROWS


@pytest.mark.parametrize(
    "build, experts",
    [
        # block-FP8 experts, whatever native_fp4 says
        (dict(), (False, False, False, False)),
        (dict(native_fp4=True), (False, False, False, False)),
        # MXFP4 experts: with MXFP4 rows too, or with MXFP8 rows on the FP4 MFMA in
        # ATOM's layout
        (dict(mxfp4=True), (True, False, False, True)),
        (dict(mxfp4=True, native_fp4=True), (True, True, True, False)),
    ],
)
def test_a_launch_is_built_for_its_keys_expert_format(monkeypatch, build, experts):
    _, built = _built(monkeypatch, **build)
    names = ("expert_mxfp4", "atom_experts", "native_fp4_mfma", "act_fp4")
    assert tuple(built[name] for name in names) == experts
