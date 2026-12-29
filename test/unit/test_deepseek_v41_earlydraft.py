"""The early draft launch of the gfx1250 DSpark rounds (``EARLY_DRAFT``: on at TP8).

- ``_round_glue`` + ``_round_mids`` write the same bytes as the late path:
  ``_round_epilogue``, then the next round's ``_fill_pages`` (window) and
  ``_round_prologue`` (kernel drafts). Run under Triton's interpreter.
- ``_early_bound``: the host guard that the next round's rows are allocated.
- The launch order of the rounds with the early launch off (TP4), on, and on with the
  guard failing (the late path), with a fake runner and recorded launches."""

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

import triton_interpreter  # noqa: E402

from sgl_amd_mono.deepseek_v41.gfx1250 import dspark_runtime as DR  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.inputs import (  # noqa: E402
    StepPages,
    _fill_pages,
)

ROWS = DR.ROWS


# ---------------------------------------------------------------- the kernels
def _state(seq, acc, depth, page, pages, gen):
    """A round's inputs and the caches it reads: a req_to_token row whose pages are
    scattered over the pool, SWA mappings that keep a page's offsets, and page tables
    full of junk (so a missed write shows)."""
    ri = lambda lo, hi, *shape: torch.randint(lo, hi, shape, generator=gen)  # noqa: E731
    pool_pages = pages + 8
    perm = torch.randperm(pool_pages, generator=gen)[:pages]
    off = torch.arange(page)
    row = torch.cat([p * page + off for p in perm.tolist()]).to(torch.int32)
    swa = torch.full((pool_pages * page + 1,), -1, dtype=torch.int64)
    dswa = torch.full((pool_pages * page + 1,), -1, dtype=torch.int64)
    for p in perm.tolist():
        swa[p * page + off] = int(ri(0, 4 * pages)) * page + off
        dswa[p * page + off] = int(ri(0, 4 * pages)) * page + off
    tok = ri(0, 1000, ROWS).to(torch.int32)
    tok[acc + 1 :] = -1
    s = {
        "tok": tok,
        "verdict": torch.tensor([acc, ROWS - 1 - acc, 0], dtype=torch.int32),
        "seq": torch.tensor([seq], dtype=torch.int64),
        "acc": torch.zeros(1, dtype=torch.int32),
        "out": torch.zeros(1, ROWS, dtype=torch.int64),
        "bonus": torch.zeros(1, dtype=torch.int64),
        "newseq": torch.zeros(1, dtype=torch.int64),
        "hist": ri(0, 1000, depth).to(torch.int32),
        "ids": ri(0, 1000, ROWS).to(torch.int32),
        "rseq": ri(0, 9, 4).to(torch.int64),
        "rbonus": ri(0, 9, 4).to(torch.int64),
        "stop": ri(0, 9, 4).to(torch.int32),
        "stamps": ri(0, 1 << 40, 5).to(torch.int64),
        "stop_dst": torch.zeros(4, dtype=torch.int32),
        "stamps_dst": torch.zeros(5, dtype=torch.int64),
        "row": row,
        "swa": swa,
        "dswa": dswa,
        "full": ri(-50, 50, 1, pages + 4).to(torch.int32),
        "win": ri(-50, 50, 1, pages + 4).to(torch.int32),
        "draft": ri(-50, 50, 1, pages + 4).to(torch.int32),
        "win_pos": ri(0, 9, ROWS).to(torch.int64),
        "win_loc": ri(0, 9, ROWS).to(torch.int64),
        "pos": ri(0, 9, ROWS).to(torch.int64),
        "vids": ri(0, 9, 1, ROWS).to(torch.int64),
        "look": ri(0, 9, 1, depth).to(torch.int32),
        "mids": ri(0, 1000, 8).to(torch.int32),
        "bad": torch.zeros(1, dtype=torch.int32),
    }
    return s


def _epilogue_args(s, relay):
    return (
        s["tok"],
        s["verdict"],
        s["seq"],
        s["acc"],
        s["out"],
        s["bonus"],
        s["newseq"],
        s["hist"],
        s["ids"],
        s["rseq"][2:] if relay else s["newseq"],
        s["rbonus"][2:] if relay else s["bonus"],
        s["stop"],
        s["stamps"],
        s["stop_dst"],
        s["stamps_dst"],
    )


def _late(s, prefix, page, block, relay):
    """The late path: the epilogue, then the next round's window fill (host bound
    ``prefix``) and prologue on the kernel's drafts."""
    depth = s["hist"].numel()
    DR._round_epilogue[(1,)](
        *_epilogue_args(s, relay),
        ROWS=ROWS,
        DEPTH=depth,
        COMMIT=True,
        RELAY=relay,
        NSTOP=4,
        NSTAMP=5,
        NSTAMP_P2=8,
    )
    n = -(-prefix // page)
    last = (prefix + ROWS - 1) // page + 1
    _fill_pages[(-(-last // block),)](
        s["row"],
        s["win_pos"],
        s["win_loc"],
        s["swa"],
        s["dswa"],
        s["full"],
        s["win"],
        s["draft"],
        n,
        last,
        s["newseq"],
        P=page,
        ROWS=ROWS,
        HAS_DRAFT=True,
        BLOCK=block,
        WINDOW=True,
    )
    DR._round_prologue[(1,)](
        s["bonus"],
        s["mids"],
        s["vids"],
        s["win_pos"],
        s["hist"],
        s["vids"],
        s["ids"],
        s["pos"],
        s["look"],
        KERNEL_DRAFTS=True,
        ROWS=ROWS,
        DEPTH=depth,
        DEPTH_P2=8,
    )


def _early(s, nxt, page, block, relay):
    """The glue with the host bound ``nxt``, then the drafts behind it."""
    depth = s["hist"].numel()
    last = (nxt + ROWS - 1) // page + 1
    DR._round_glue[(-(-last // block),)](
        *_epilogue_args(s, relay),
        s["row"],
        s["swa"],
        s["dswa"],
        s["full"],
        s["win"],
        s["draft"],
        -(-nxt // page),
        last,
        nxt,
        s["win_pos"],
        s["win_loc"],
        s["pos"],
        s["vids"],
        s["look"],
        s["bad"],
        P=page,
        ROWS=ROWS,
        DEPTH=depth,
        RELAY=relay,
        NSTOP=4,
        NSTAMP=5,
        NSTAMP_P2=8,
        BLOCK=block,
    )
    DR._round_mids[(1,)](s["mids"], s["vids"], s["ids"], ROWS=ROWS)


def _glue_vs_late(cases):
    """(interpreted) For each case, the names of the outputs where the early path
    differs from the late one. ``slack`` > 0: the glue's host bound is that far past
    the next round's start and the late fill takes the start itself (an exact host
    bound): the page tables are compared over the pages the step reads. Otherwise both
    take the bound ``-slack`` past the start, and every byte is compared."""
    page, block = 16, 4
    out = []
    for seq, acc, depth, relay, slack, seed in cases:
        gen = torch.Generator().manual_seed(seed)
        pages = (seq + 2 * ROWS + abs(slack) + 4 * page) // page + 2
        s = _state(seq, acc, depth, page, pages, gen)
        a = {k: v.clone() for k, v in s.items()}
        b = {k: v.clone() for k, v in s.items()}
        new = seq + acc + 1
        nxt = new + abs(slack)
        _late(a, new if slack > 0 else nxt, page, block, relay)
        _early(b, nxt, page, block, relay)
        reach = (new + ROWS - 1) // page + 1
        diff = []
        for k in a:
            x, y = a[k], b[k]
            if k in ("full", "win", "draft") and slack > 0:
                x, y = x[:, :reach], y[:, :reach]
            if k == "bad":
                continue
            if not torch.equal(x, y):
                diff.append(k)
        if int(b["bad"][0]) != 0:
            diff.append("bad set")
        out.append(diff)
    return out


def _glue_flags_a_short_bound(seq, acc):
    """(interpreted) BAD after a glue whose host bound is below the next round's start."""
    page, block = 16, 4
    gen = torch.Generator().manual_seed(7)
    s = _state(seq, acc, 3, page, (seq + 6 * ROWS) // page + 4, gen)
    _early(s, seq + acc, page, block, True)  # one short of seq + acc + 1
    return int(s["bad"][0])


def test_the_glue_writes_what_the_epilogue_fill_and_prologue_write():
    cases = []
    seed = 0
    for seq in (3, 14, 15, 16, 47, 250):  # around page edges of 16
        for acc in range(ROWS):
            for depth, relay in ((3, True), (8, False)):
                for slack in (-9, 0, 11):
                    seed += 1
                    cases.append((seq, acc, depth, relay, slack, seed))
    got = triton_interpreter.run(__file__, "_glue_vs_late", cases)
    bad = [(c, d) for c, d in zip(cases, got) if d]
    assert not bad, bad[:5]


def test_the_glue_flags_a_host_bound_below_the_next_start():
    assert triton_interpreter.run(__file__, "_glue_flags_a_short_bound", 40, 3) == 1
    assert triton_interpreter.run(__file__, "_glue_flags_a_short_bound", 40, 0) == 1


def _glue_then_check(corrupt):
    """(interpreted) ``_early_glue`` and ``_round_mids`` on a runtime's buffers, then the
    next round's ``_check_early`` (``SGLANG_AMD_MONO_EARLY_DRAFT_CHECK=1``), after corrupting
    one of the buffers the glue wrote. Returns "ok <checked>" or the error."""
    page, seq, acc, slot = 16, 40, 2, 1
    s = _state(seq, acc, 3, page, 20, torch.Generator().manual_seed(3))
    rt = DR.Gfx1250DSparkRuntime.__new__(DR.Gfx1250DSparkRuntime)
    rt.pages = StepPages(24, page, "cpu")
    rt.check_pages = StepPages(24, page, "cpu")
    rt.req_to_token = torch.zeros(4, s["row"].numel(), dtype=torch.int32)
    rt.req_to_token[slot] = s["row"]
    rt.pool = SimpleNamespace(full_to_swa_index_mapping=s["swa"])
    rt.dpool = SimpleNamespace(full_to_swa_index_mapping=s["dswa"])
    rt.ids = s["ids"]
    rt.verify_ids = torch.zeros(1, ROWS, dtype=torch.int64)
    rt.positions = torch.zeros(ROWS, dtype=torch.int64)
    rt.lookback = torch.zeros(1, 3, dtype=torch.int32)
    rt.history = torch.zeros(4, 3, dtype=torch.int32)
    rt.history[slot] = s["hist"]
    rt.early_pos = torch.zeros(2, ROWS, dtype=torch.int64)
    rt.early_loc = torch.zeros(2, ROWS, dtype=torch.int64)
    rt._early_slot, rt.early_checked = 0, 0
    rt.early_bad = torch.zeros(1, dtype=torch.int32)
    mids = s["mids"][:5].view(1, 5)
    rt.runner = SimpleNamespace(draft_ids=lambda n: mids)
    new_seq = torch.zeros(1, dtype=torch.int64)
    bonus = torch.zeros(1, dtype=torch.int64)
    status = (s["stop"], s["stamps"], s["stop_dst"], s["stamps_dst"])
    new = seq + acc + 1
    rt._early_glue(
        new + 3,
        slot,
        s["tok"].view(1, ROWS),
        s["verdict"].view(3, 1),
        s["seq"],
        s["acc"],
        s["out"],
        bonus,
        new_seq,
        rt.history[slot],
        None,
        status,
    )
    DR._round_mids[(1,)](rt.runner.draft_ids(1), rt.verify_ids, rt.ids, ROWS=ROWS)
    if corrupt == "page":
        rt.pages.draft[0, (new + ROWS - 1) // page] += 1
    elif corrupt == "lookback":
        rt.lookback[0, 2] += 1
    elif corrupt == "ids":
        rt.ids[3] += 1
    batch = SimpleNamespace(
        seq_lens=new_seq, spec_info=SimpleNamespace(bonus_tokens=bonus)
    )
    try:
        rt._check_early(batch, slot, new, 0)
    except RuntimeError as err:
        return str(err)
    return f"ok {rt.early_checked} {int(rt.early_bad[0])} {int(new_seq[0])}"


def test_the_check_mode_passes_the_glue_and_names_a_corrupted_input():
    assert triton_interpreter.run(__file__, "_glue_then_check", "") == "ok 1 0 43"
    for corrupt, name in (
        ("page", "draft pages"),
        ("lookback", "lookback"),
        ("ids", "'ids'"),
    ):
        got = triton_interpreter.run(__file__, "_glue_then_check", corrupt)
        assert "differ from the late path" in got and name in got, got


def _glue_rebind_check(seq, acc, protected, prompt, refill):
    """(interpreted) A request at SGLang's scale (page 256): its round at
    ``seq - acc - 1`` ends with ``_early_glue``; then SGLang inserts its prompt into
    the prefix tree, which already holds ``[protected, page floor of prompt)`` on
    other pages, and points the row there (the duplicates freed); then the early
    round at ``seq`` is checked. ``refill``: the early round fills its page tables
    again first, as ``_round`` does when ``cache_protected_len`` moved. Returns
    "ok" or the error."""
    page, slot = 256, 1
    gen = torch.Generator().manual_seed(5)
    prev = seq - acc - 1
    nxt = prev + 2 * ROWS  # ``_early_bound`` with the commit one round late
    rows = -(-(nxt + ROWS) // page) + 1
    tree = prompt // page - protected // page  # pages the tree holds a copy of
    pool_pages = rows + tree + 8
    perm = torch.randperm(pool_pages, generator=gen).tolist()
    off = torch.arange(page)
    row = torch.cat([p * page + off for p in perm[:rows]]).to(torch.int32)
    swa = torch.full((pool_pages * page + 1,), -1, dtype=torch.int64)
    dswa = torch.full((pool_pages * page + 1,), -1, dtype=torch.int64)
    for k, p in enumerate(perm):
        swa[p * page + off] = (k + 1) * page + off
        dswa[p * page + off] = (k + 3) * page + off
    s = _state(prev, acc, 3, page, 4, gen)
    rt = DR.Gfx1250DSparkRuntime.__new__(DR.Gfx1250DSparkRuntime)
    rt.pages = StepPages((1 << 20) // page + 1, page, "cpu")
    rt.check_pages = StepPages((1 << 20) // page + 1, page, "cpu")
    rt.req_to_token = torch.zeros(4, row.numel(), dtype=torch.int32)
    rt.req_to_token[slot] = row
    rt.pool = SimpleNamespace(full_to_swa_index_mapping=swa)
    rt.dpool = SimpleNamespace(full_to_swa_index_mapping=dswa)
    rt.ids = s["ids"]
    rt.verify_ids = torch.zeros(1, ROWS, dtype=torch.int64)
    rt.positions = torch.zeros(ROWS, dtype=torch.int64)
    rt.win_pos = torch.zeros(ROWS, dtype=torch.int64)
    rt.win_loc = torch.zeros(ROWS, dtype=torch.int64)
    rt.lookback = torch.zeros(1, 3, dtype=torch.int32)
    rt.history = torch.zeros(4, 3, dtype=torch.int32)
    rt.history[slot] = s["hist"]
    rt.early_pos = torch.zeros(2, ROWS, dtype=torch.int64)
    rt.early_loc = torch.zeros(2, ROWS, dtype=torch.int64)
    rt._early_slot, rt.early_checked = 0, 0
    rt.early_bad = torch.zeros(1, dtype=torch.int32)
    mids = s["mids"][:5].view(1, 5)
    rt.runner = SimpleNamespace(draft_ids=lambda n: mids)
    new_seq = torch.zeros(1, dtype=torch.int64)
    bonus = torch.zeros(1, dtype=torch.int64)
    status = (s["stop"], s["stamps"], s["stop_dst"], s["stamps_dst"])
    rt._early_glue(
        nxt,
        slot,
        s["tok"].view(1, ROWS),
        s["verdict"].view(3, 1),
        s["seq"],
        s["acc"],
        s["out"],
        bonus,
        new_seq,
        rt.history[slot],
        None,
        status,
    )
    DR._round_mids[(1,)](rt.runner.draft_ids(1), rt.verify_ids, rt.ids, ROWS=ROWS)
    # the insert: the row names the tree's pages past the protected prefix
    lo, hi = protected // page * page, prompt // page * page
    spare = perm[rows:]
    rt.req_to_token[slot, lo:hi] = torch.cat(
        [p * page + off for p in spare[: (hi - lo) // page]]
    ).to(torch.int32)
    batch = SimpleNamespace(
        seq_lens=new_seq, spec_info=SimpleNamespace(bonus_tokens=bonus)
    )
    bound = nxt + ROWS  # SGLang's allocation (``nxt_kv_lens_cpu``)
    if refill:
        rt.pages.fill_window(
            rt.req_to_token[slot],
            bound,
            new_seq,
            swa,
            dswa,
            rt.win_pos,
            rt.win_loc,
        )
    assert int(new_seq[0]) == seq
    try:
        rt._check_early(batch, slot, bound, 0)
    except RuntimeError as err:
        return str(err)
    return "ok"


def test_a_row_sglang_points_at_the_tree_after_the_glue_needs_new_page_tables():
    # the g13 AgentX failure: prompt inserted after the glue, pages 1172..1318 of
    # the row moved to the tree's; the window (page 1319) did not move
    got = triton_interpreter.run(
        __file__, "_glue_rebind_check", 337857, 2, 300032, 337853, False
    )
    assert got == (
        "gfx1250 step: an early round's inputs differ from the late path's: "
        "['full pages'] (sequence length 337857, slot 1)"
    ), got
    # a moved page inside the sliding window: the SWA tables are stale too
    got = triton_interpreter.run(
        __file__, "_glue_rebind_check", 337700, 2, 300032, 337690, False
    )
    assert "['full pages', 'window pages', 'draft pages']" in got, got
    for args in ((337857, 2, 300032, 337853), (337700, 2, 300032, 337690)):
        got = triton_interpreter.run(__file__, "_glue_rebind_check", *args, True)
        assert got == "ok", got


# ---------------------------------------------------------------- the host guard
def _bare(page=16, pages=64):
    rt = DR.Gfx1250DSparkRuntime.__new__(DR.Gfx1250DSparkRuntime)
    rt.pages = StepPages(pages, page, "cpu")
    return rt


def _req(committed, allocated, rid="a", slot=1):
    kv = SimpleNamespace(
        req_pool_idx=slot,
        kv_committed_len=committed,
        kv_allocated_len=allocated,
        cache_protected_len=0,
    )
    params = SimpleNamespace(top_k=1, temperature=0.0, top_p=1.0, min_p=0.0)
    return SimpleNamespace(rid=rid, kv=kv, sampling_params=params)


def test_the_guard_bounds_the_next_start_by_the_commit_lag():
    rt = _bare()
    # SGLang's bound is its allocation: the commit lag is the tighter one
    assert rt._early_bound(_req(100, 256), 256) == 100 + 2 * ROWS
    # an exact host length is tighter still
    assert rt._early_bound(_req(100, 256), 103) == 103 + ROWS
    # the next round's rows must lie in the allocation
    assert rt._early_bound(_req(100, 100 + 3 * ROWS), 999) == 100 + 2 * ROWS
    assert rt._early_bound(_req(100, 100 + 3 * ROWS - 1), 999) is None
    assert rt._early_bound(_req(250, 262), 262) is None


def test_the_guard_refuses_a_next_round_past_the_page_tables():
    rt = _bare(page=16, pages=8)
    # next start 85 + 12 = 97: its pages (7) and one more do not fit 8
    assert rt._early_bound(_req(85, 1 << 20), 1 << 20) is None
    assert rt._early_bound(_req(60, 1 << 20), 1 << 20) == 72


def test_the_early_launch_is_on_at_tp8_only():
    assert DR.EARLY_DRAFT == (DR.D.TP == 8)
    hook = os.environ.get("SGLANG_AMD_MONO_EARLY_DRAFT_CHECK") == "1"
    assert DR.EARLY_CHECK == (DR.EARLY_DRAFT and hook)


# ---------------------------------------------------------------- the rounds
class _Kernel:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def __getitem__(self, grid):
        def launch(*args, **kw):
            self.log.append(self.name)
            self.log.calls[self.name] = (grid, args, kw)

        return launch


class _Log(list):
    def __init__(self):
        super().__init__()
        self.calls = {}


class _Runner:
    """``StepRunner``'s held draft launch and outputs, recording the launches."""

    rank = 0
    serving = True

    max_requests = 1

    def __init__(self, log):
        self.log, self._pending, self._steps = log, None, 1

    @property
    def draft_held(self):
        return self._pending is not None

    def drop_draft(self):
        self._pending = None

    def launch_draft(self):
        if self._pending is not None:
            self._pending = None
            self.log.append("draft")

    def prime_draft(self, *args, **kw):
        self._pending = None
        self.log.append("prime")

    def step(self, *args, end=None, kernel_drafts=False, **kw):
        if not kernel_drafts:
            self.drop_draft()
        self.launch_draft()
        self.log.append("step")
        self._pending = True
        self._steps += 1

    def verify_outputs(self, requests, copy=True):
        return torch.zeros(1, ROWS, dtype=torch.int32), torch.zeros(
            3, 1, dtype=torch.int32
        )

    def status_slot(self):
        z = torch.zeros(4, dtype=torch.int32)
        return z, torch.zeros(5, dtype=torch.int64), z.clone(), torch.zeros(5)

    def draft_ids(self, requests):
        return torch.arange(5, dtype=torch.int32).view(1, 5)


def _runtime(monkeypatch, early):
    log = _Log()
    for name in ("_round_epilogue", "_round_prologue", "_round_glue", "_round_mids"):
        monkeypatch.setattr(DR, name, _Kernel(name[len("_round_") :], log))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(DR, "EARLY_CHECK", False)
    window = SimpleNamespace(
        verify_cache_loc=torch.zeros(ROWS, dtype=torch.int64),
        positions_2d=torch.zeros(1, ROWS, dtype=torch.int64),
    )
    fakes = {
        "sglang.srt.layers.logits_processor": SimpleNamespace(
            LogitsProcessorOutput=lambda **kw: SimpleNamespace(**kw)
        ),
        "sglang.srt.managers.utils": SimpleNamespace(
            GenerationBatchResult=lambda **kw: SimpleNamespace(**kw)
        ),
        "sglang.srt.speculative.dspark_components.dspark_draft": SimpleNamespace(
            make_next_draft_input=lambda **kw: SimpleNamespace(**kw)
        ),
        "sglang.srt.speculative.dspark_components.dspark_planner": SimpleNamespace(
            alloc_verify_window=lambda **kw: window
        ),
    }
    import sys

    for mod, fake in fakes.items():
        monkeypatch.setitem(sys.modules, mod, fake)

    rt = DR.Gfx1250DSparkRuntime.__new__(DR.Gfx1250DSparkRuntime)
    binding = {
        "device": "cpu",
        "target_model_runner": None,
        "proposer": None,
        "block_pos_offsets": torch.arange(ROWS),
        "prepare_inputs_once": False,
    }
    rt.binding = SimpleNamespace(pull=binding.__getitem__)
    rt.runner = _Runner(log)
    rt.off, rt._ready, rt._rid, rt._req_slot = None, True, None, None
    rt.served = rt.declined = rt.kernel_drafted = rt.primed = 0
    rt.first_acc = rt.first_n = 0
    rt._first_slot, rt._why = None, {}
    rt.pages = StepPages(64, 16, "cpu")
    rt.pages.fill = lambda *a, **k: log.append("fill")
    rt.pages.fill_window = lambda *a, **k: log.append("fill_window")
    mapping = torch.zeros(4096, dtype=torch.int64)
    rt.pool = rt.dpool = SimpleNamespace(full_to_swa_index_mapping=mapping)
    rt.req_to_token = torch.zeros(4, 1024, dtype=torch.int32)
    rt.ids = torch.zeros(ROWS, dtype=torch.int32)
    rt.verify_ids = torch.zeros(1, ROWS, dtype=torch.int64)
    rt.positions = torch.zeros(ROWS, dtype=torch.int64)
    rt.win_pos = torch.zeros(ROWS, dtype=torch.int64)
    rt.win_loc = torch.zeros(ROWS, dtype=torch.int64)
    rt.out_slots = torch.zeros(DR.OUT_SLOTS, ROWS, dtype=torch.int64)
    rt.acc_slots = torch.zeros(DR.OUT_SLOTS, 1, dtype=torch.int32)
    rt.out_slot = 0
    rt._window_fill = True
    rt.table_rows = torch.zeros(ROWS, dtype=torch.int32)
    rt.lookback = torch.zeros(1, 3, dtype=torch.int32)
    rt.states = {}
    rt.history = torch.zeros(4, 3, dtype=torch.int32)
    rt.ngram = None
    rt._commit_in_epilogue = True
    rt.relay = None
    rt.early = early
    rt._early, rt.early_rounds, rt.early_checked = None, 0, 0
    rt.early_refilled = 0
    if early:
        rt.early_pos = torch.zeros(2, ROWS, dtype=torch.int64)
        rt.early_loc = torch.zeros(2, ROWS, dtype=torch.int64)
        rt._early_slot = 0
        rt.early_bad = torch.zeros(1, dtype=torch.int32)
    return rt, log


def _batch(req, seq):
    info = SimpleNamespace(
        bonus_tokens=torch.tensor([7]),
        nxt_kv_lens_cpu=torch.tensor([req.kv.kv_allocated_len]),
    )
    return SimpleNamespace(
        reqs=[req],
        seq_lens=torch.tensor([seq]),
        seq_lens_cpu=None,
        spec_info=info,
        req_pool_indices=torch.tensor([req.kv.req_pool_idx]),
        out_cache_loc=None,
        sampling_info=None,
        return_logprob=False,
    )


def _rounds(rt, log, reqs):
    """Runs one round a request; returns each round's launches and publishes."""
    out = []
    for req, seq in reqs:
        del log[:]
        rt._round(_batch(req, seq), lambda new: log.append("publish"))
        out.append(list(log))
    return out


FIRST = ["prime", "prologue", "step"]
LATE = ["fill_window", "draft", "prologue", "step"]


def test_the_rounds_keep_their_launches_with_the_knob_off(monkeypatch):
    rt, log = _runtime(monkeypatch, early=False)
    req = _req(100, 256)
    got = _rounds(rt, log, [(req, 100), (req, 104), (req, 108)])
    assert got[0] == ["fill"] + FIRST + ["epilogue", "publish"]
    assert got[1] == got[2] == LATE + ["epilogue", "publish"]
    assert rt._early is None and rt.early_rounds == 0


def test_an_allocated_next_round_launches_its_draft_after_the_glue(monkeypatch):
    rt, log = _runtime(monkeypatch, early=True)
    req = _req(100, 256)
    got = _rounds(rt, log, [(req, 100), (req, 104), (req, 108)])
    early = ["glue", "publish", "draft", "mids"]
    assert got[0] == ["fill"] + FIRST + early
    # no window fill, held draft launch or prologue: the glue and mids wrote them
    assert got[1] == got[2] == ["step"] + early
    assert rt.early_rounds == 3 and rt.kernel_drafted == 2
    assert rt._early == ("a", 1, 0, 0)  # window slots 0, 1, 0
    grid, args, kw = log.calls["glue"]
    nxt = 100 + 2 * ROWS
    assert args[23] == nxt and args[22] == (nxt + ROWS - 1) // 16 + 1
    assert args[24].data_ptr() == rt.early_pos[0].data_ptr()
    assert args[26] is rt.positions and args[8] is rt.ids
    assert grid == (1,)


def test_an_unallocated_next_round_takes_the_late_path(monkeypatch):
    rt, log = _runtime(monkeypatch, early=True)
    short = _req(100, 100 + 3 * ROWS - 1)
    ok = _req(100, 256)
    got = _rounds(rt, log, [(short, 100), (short, 104), (ok, 108), (short, 112)])
    assert got[0] == ["fill"] + FIRST + ["epilogue", "publish"]
    assert got[1] == LATE + ["epilogue", "publish"]
    assert got[2] == LATE + ["glue", "publish", "draft", "mids"]
    assert got[3] == ["step", "epilogue", "publish"]  # early drafts, held none


def test_another_request_or_a_decline_drops_the_early_round(monkeypatch):
    rt, log = _runtime(monkeypatch, early=True)
    a, b = _req(100, 256, rid="a"), _req(10, 256, rid="b", slot=2)
    got = _rounds(rt, log, [(a, 100), (b, 10)])
    assert got[1] == ["fill"] + FIRST + ["glue", "publish", "draft", "mids"]
    rt._decline("2 requests")
    assert rt._early is None
    got = _rounds(rt, log, [(b, 14)])
    assert got[0][:2] == ["fill", "prime"]


def test_an_early_round_after_sglang_moved_the_row_fills_its_pages(monkeypatch):
    rt, log = _runtime(monkeypatch, early=True)
    req = _req(100, 256)
    _rounds(rt, log, [(req, 100)])
    # the prefill's insert into the prefix tree, processed after this round's launch
    req.kv.cache_protected_len = 64
    got = _rounds(rt, log, [(req, 104), (req, 108)])
    early = ["glue", "publish", "draft", "mids"]
    assert got[0] == ["fill_window", "step"] + early
    assert got[1] == ["step"] + early
    assert rt.early_refilled == 1 and rt.early_rounds == 3


def test_a_glue_past_its_bound_stops_the_next_early_round(monkeypatch):
    rt, log = _runtime(monkeypatch, early=True)
    req = _req(100, 256)
    _rounds(rt, log, [(req, 100)])
    rt.early_bad[0] = 1
    with pytest.raises(RuntimeError, match="past its host bound"):
        _rounds(rt, log, [(req, 104)])


def _serve(rt, log, req, seq, seeded=False):
    """``decode_round`` of one round; returns its result and launches."""
    del log[:]
    batch = _batch(req, seq)
    facts = SimpleNamespace(edits_logits=False, seeded=seeded)
    batch.sampling_info = SimpleNamespace(facts=facts)
    out = rt.decode_round(batch, on_publish=lambda new: log.append("publish"))
    return out, list(log)


def test_the_length_refusal_names_the_page_tables_and_the_step_limits():
    assert _bare(page=16, pages=64)._length_refusal(992) is None
    assert "page tables" in _bare(page=16, pages=64)._length_refusal(993)
    rt = _bare(page=16, pages=(1 << 20) // 16 + 2)
    assert rt._length_refusal((1 << 20) - ROWS) is None
    assert "index scorer" in rt._length_refusal((1 << 20) - ROWS + 1)


def test_a_round_past_the_page_tables_declines_before_any_launch(monkeypatch):
    import sys

    rt, log = _runtime(monkeypatch, early=True)
    planner = sys.modules["sglang.srt.speculative.dspark_components.dspark_planner"]
    alloc = planner.alloc_verify_window
    monkeypatch.setattr(
        planner, "alloc_verify_window", lambda **kw: log.append("alloc") or alloc(**kw)
    )
    req = _req(100, 256)
    assert _serve(rt, log, req, 100)[0] is not None
    assert rt._early is not None  # the next round's draft launch ran
    # SGLang's host bound (its allocation) is past the 64 pages of 16
    req.kv.kv_allocated_len = 993
    out, got = _serve(rt, log, req, 104)
    assert out is None and got == []
    assert rt.off is None and rt.declined == 1
    assert rt._early is None and not rt.runner.draft_held
    # a shorter round runs on the kernel again
    out, got = _serve(rt, log, _req(10, 256, rid="b", slot=2), 10)
    assert out is not None and "alloc" in got and "step" in got


def test_a_request_with_a_seed_declines(monkeypatch):
    rt, log = _runtime(monkeypatch, early=False)
    req = _req(100, 256)
    out, got = _serve(rt, log, req, 100, seeded=True)
    assert out is None and got == [] and rt.off is None
    assert rt._why == {"a sampling seed": 1}
    out, got = _serve(rt, log, req, 100)
    assert out is not None and "step" in got
