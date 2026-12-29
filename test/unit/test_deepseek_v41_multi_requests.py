"""Rounds of several requests on the gfx1250 step (``_round_multi``).

- ``_fill_windows``, ``_round_prologue_multi`` and ``_round_epilogue_multi`` write, for each
  request of a batch, the bytes the one-request launches write for it, and nothing else.
  Run under Triton's interpreter.
- The served widths and the environment variable that bounds them.
- Each width records its launches' end addresses in a slot of its own."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

import triton_interpreter  # noqa: E402

from sgl_amd_mono.deepseek_v41.gfx1250 import config  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250 import dspark_runtime as DR  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250 import inputs as I  # noqa: E402

ROWS = DR.ROWS
PAGE, PAGES, BLOCK, DEPTH, SLOTS = 16, 40, 8, 3, 12


def _batch(n, seed, relay):
    g = torch.Generator().manual_seed(seed)
    ri = lambda lo, hi, *shape: torch.randint(lo, hi, shape, generator=g)  # noqa: E731
    width = PAGES * PAGE
    pool = SLOTS * PAGES
    perm = torch.randperm(pool, generator=g).view(SLOTS, PAGES)
    off = torch.arange(PAGE)
    r2t = (perm[:, :, None] * PAGE + off).view(SLOTS, width).to(torch.int32)
    swa = (ri(0, 999, pool)[:, None] * PAGE + off).reshape(-1)
    dswa = (ri(0, 999, pool)[:, None] * PAGE + off).reshape(-1)
    swa[: 3 * PAGE] = dswa[-3 * PAGE :] = -1
    seq = ri(1, width - 2 * ROWS - PAGE, n)
    seq[0] = PAGE * 7  # a page boundary
    if n > 1:
        seq[1] = PAGE * 7 + PAGE - 2  # rows over two pages
    acc = ri(0, ROWS, n)
    tok = ri(0, 1000, n, ROWS).to(torch.int32)
    for q in range(n):
        tok[q, int(acc[q]) + 1 :] = -1
    verdict = torch.stack([acc, ROWS - 1 - acc, acc * 0]).to(torch.int32)
    return dict(
        slots=torch.randperm(SLOTS, generator=g)[:n],
        r2t=r2t, swa=swa, dswa=dswa, seq=seq, tok=tok, verdict=verdict,
        acc=torch.zeros(n, dtype=torch.int32),
        out=ri(0, 9, n, ROWS),
        bonus=ri(0, 999, n),
        newseq=torch.zeros(n, dtype=torch.int64),
        hist=ri(0, 1000, SLOTS, DEPTH).to(torch.int32),
        ids=ri(0, 1000, n, ROWS).to(torch.int32),
        rseq=ri(0, 9, SLOTS), rbonus=ri(0, 9, SLOTS),
        stop=ri(0, 9, 4).to(torch.int32), stamps=ri(0, 1 << 40, 5),
        stop_dst=torch.zeros(4, dtype=torch.int32),
        stamps_dst=torch.zeros(5, dtype=torch.int64),
        full=ri(-50, 50, n + 1, PAGES + 3).to(torch.int32),
        win=ri(-50, 50, n + 1, PAGES + 3).to(torch.int32),
        draft=ri(-50, 50, n + 1, PAGES + 3).to(torch.int32),
        wpos=ri(0, 9, n, ROWS), wloc=ri(0, 9, n, ROWS),
        pos=ri(0, 9, n, ROWS), vids=ri(0, 9, n, ROWS),
        vin=ri(0, 999, n, ROWS),
        look=ri(0, 9, n + 1, DEPTH).to(torch.int32),
        mids=ri(0, 1000, n, ROWS - 1).to(torch.int32),
    )  # fmt: skip


def _multi(s, n, relay, kernel_drafts):
    bound = int(s["seq"].max()) + 5
    blocks = -(-((bound + ROWS - 1) // PAGE + 1) // BLOCK)
    I._fill_windows[(blocks * n,)](
        s["r2t"], s["slots"], s["seq"], s["swa"], s["dswa"], s["full"], s["win"],
        s["draft"], s["wpos"], s["wloc"], blocks, s["r2t"].stride(0), s["full"].stride(0),
        P=PAGE, ROWS=ROWS, BLOCK=BLOCK,
    )  # fmt: skip
    DR._round_prologue_multi[(n,)](
        s["bonus"], s["mids"], s["vids"] if kernel_drafts else s["vin"], s["wpos"],
        s["hist"], s["slots"], s["vids"], s["ids"], s["pos"], s["look"],
        s["hist"].stride(0), s["look"].stride(0),
        KERNEL_DRAFTS=kernel_drafts, ROWS=ROWS, DEPTH=DEPTH, DEPTH_P2=4,
    )  # fmt: skip
    DR._round_epilogue_multi[(n,)](
        s["tok"], s["verdict"], s["seq"], s["acc"], s["out"], s["bonus"], s["newseq"],
        s["hist"], s["ids"], s["slots"], s["rseq"] if relay else s["newseq"],
        s["rbonus"] if relay else s["bonus"], s["stop"], s["stamps"], s["stop_dst"],
        s["stamps_dst"], s["hist"].stride(0),
        ROWS=ROWS, DEPTH=DEPTH, RELAY=relay, NSTOP=4, NSTAMP=5, NSTAMP_P2=8,
    )  # fmt: skip


def _single(s, n, relay, kernel_drafts):
    """The one-request launches, request by request."""
    for q in range(n):
        slot, seq = int(s["slots"][q]), int(s["seq"][q])
        last = (seq + ROWS - 1) // PAGE + 1
        I._fill_pages[(-(-last // BLOCK),)](
            s["r2t"][slot], s["wpos"][q], s["wloc"][q], s["swa"], s["dswa"], s["full"][q],
            s["win"][q], s["draft"][q], -(-seq // PAGE), last, s["seq"][q:],
            P=PAGE, ROWS=ROWS, HAS_DRAFT=True, BLOCK=BLOCK, WINDOW=True,
        )  # fmt: skip
        DR._round_prologue[(1,)](
            s["bonus"][q:], s["mids"][q], s["vids"][q] if kernel_drafts else s["vin"][q],
            s["wpos"][q], s["hist"][slot], s["vids"][q], s["ids"][q], s["pos"][q],
            s["look"][q],
            KERNEL_DRAFTS=kernel_drafts, ROWS=ROWS, DEPTH=DEPTH, DEPTH_P2=4,
        )  # fmt: skip
        DR._round_epilogue[(1,)](
            s["tok"][q], s["verdict"][0, q:], s["seq"][q:], s["acc"][q:], s["out"][q],
            s["bonus"][q:], s["newseq"][q:], s["hist"][slot], s["ids"][q],
            s["rseq"][slot:] if relay else s["newseq"][q:],
            s["rbonus"][slot:] if relay else s["bonus"][q:],
            s["stop"], s["stamps"], s["stop_dst"], s["stamps_dst"],
            ROWS=ROWS, DEPTH=DEPTH, COMMIT=True, RELAY=relay, NSTOP=4, NSTAMP=5, NSTAMP_P2=8,
        )  # fmt: skip


def compare(cases):
    res = []
    for n, seed, relay, kd in cases:
        a, b = _batch(n, seed, relay), _batch(n, seed, relay)
        _multi(a, n, relay, kd)
        _single(b, n, relay, kd)
        res.append([k for k in a if not torch.equal(a[k], b[k])])
        fresh = _batch(n, seed, relay)
        for k in ("full", "win", "draft", "hist", "ids", "acc", "newseq", "look"):
            assert not torch.equal(a[k], fresh[k]), f"{k} was not written"
    return res


CASES = [
    (n, 100 * n + k, bool(k & 1), bool(k & 2))
    for n in (1, 2, 3, 5, 8)
    for k in range(4)
]


def test_a_batch_writes_what_its_requests_write_alone():
    res = triton_interpreter.run(__file__, "compare", CASES)
    assert res == [[]] * len(CASES)


@pytest.mark.parametrize("n", range(1, config.MULTI_REQUESTS + 1))
def test_max_requests(n):
    assert config.max_requests(str(n)) == n


def test_widths():
    assert config.max_requests(None) == config.max_requests("") == config.MULTI_REQUESTS
    for bad in ("0", "-1", str(config.MULTI_REQUESTS + 1)):
        with pytest.raises(ValueError):
            config.max_requests(bad)
    assert config.WIDTHS == tuple(6 * n for n in range(1, config.MAX_REQUESTS + 1))
    assert all(
        config.step_rows_served(6 * n, n) for n in range(1, config.MAX_REQUESTS + 1)
    )
    assert not config.step_rows_served(12, 1)


def test_each_width_has_its_own_code_address_slot():
    """A launch prefetches its code up to the end PC its last run recorded. A slot shared by
    two widths held another code object's end, and the prefetch read unmapped pages."""
    pytest.importorskip("flydsl")
    from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step as ST

    offs = [ST.code_end_off(rows) for rows in range(6, ST.D.T_MAX + 1, 6)]
    assert offs[0] == 131024
    assert all(a - b >= 32 for a, b in zip(offs, offs[1:]))
    assert offs[-1] >= 0 and offs[0] + 32 <= 256 * 32 * 8 * 2  # the cyc scratch
