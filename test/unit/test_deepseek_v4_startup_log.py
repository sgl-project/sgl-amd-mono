# SPDX-License-Identifier: Apache-2.0
"""What the serving test asks of the server's startup log
(``test/e2e/deepseek_v4_startup_log.py``): no server, no GPU.

The judgement is a function of the log's text, so it is tried on text.
``data/deepseek_v4_startup_log.txt`` holds a server's own startup lines (the recipe
of ``test/e2e/deepseek_v4_server.py`` with the monokernels on, MI355X, TP8, as they
were written, each from its timestamp on): the 202 lines of the 8 ranks that the
judgement reads, those of the graphs of 2 to 8 requests among them. That server's
covered verify steps hold one request, so the judgement is asked for that width
(``ONE``): it has to pass them; to refuse them with one line it requires taken out
-- every rank's line of a kind, and one rank's alone -- for that line's reason; to
refuse them with a fallback's line put in; and to keep passing where a graph of more
requests alone stays SGLang's. The second half of this file holds the same of a
server that runs the launches at both covered widths, one request a step and two
(``data/deepseek_v4_startup_log_two_requests.txt``).
"""

import importlib.util
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent / "data"
RANKS = 8


def _module():
    path = Path(__file__).resolve().parents[1] / "e2e/deepseek_v4_startup_log.py"
    spec = importlib.util.spec_from_file_location("deepseek_v4_startup_log", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sl = _module()
ONE = (1,)  # the requests a covered verify step of the sample's server holds
TEXT = (DATA / "deepseek_v4_startup_log.txt").read_text()
META = "DSV4 verify metadata: the {} graph of {} requests {}"
MARKOV = "DSpark draft: the sampled Markov block in one launch at batch sizes [1]"
# SGLang's own line of the sampled draft's proposal, and how it ends where SGLang
# handed the draft's sampler over, as both samples' servers did
PROPOSAL = "DSpark draft proposal (sampling) folded into the draft cuda graph"
HANDED = PROPOSAL + "; the NVIDIA megakernel may run it."
# a line the judgement requires: (words that only that line has, the ranks that say
# it, words of the failure when it is missing)
REQUIRED = {
    "SGLang's line of the routed steps": (sl.RUNS, RANKS, "runs the verify steps"),
    "what a rank serves": ("verify steps of 1 x 7 rows", RANKS, "what they serve"),
    "the metadata build routed": (sl.META_ROUTING, RANKS, "build is routed"),
    "the draft's kernels built": (
        sl.DRAFT_BUILT.format(batches=list(ONE)),
        RANKS,
        "built the draft's kernels",
    ),
    "the draft's kernels in the graph": (
        sl.DRAFT_RUNS.format(batch=1),
        RANKS,
        "run the draft kernels in a captured graph",
    ),
    "the first eager step": (
        "the first eager step of 1 x 7 rows",
        RANKS,
        "said their first eager step",
    ),
    "the first captured step": (
        "the first captured in a graph step of 1 x 7 rows",
        RANKS,
        "said their first captured in a graph step",
    ),
    "the metadata launch in the target's graph": (
        META.format("target verify", 1, "captures the fused build"),
        RANKS,
        "the target verify graph of 1 request(s) captured the fused metadata build",
    ),
    "the metadata launch in the draft's graph": (
        META.format("draft", 1, "captures the fused build"),
        RANKS,
        "the draft graph of 1 request(s) captured the fused metadata build",
    ),
    "the sampled Markov block's launch": (MARKOV, 1, "sampled Markov block"),
    "SGLang's line of the draft's proposal": (
        PROPOSAL,
        1,
        "how the draft's sampled proposal runs",
    ),
}
# said by every rank, held on any: one rank's line alone is not missed
ON_ANY_RANK = ("SGLang's line of the routed steps", "the metadata build routed")


def _failures(text: str) -> list:
    """The judgement of ``text`` as the log of a server of one request a step."""
    return sl.failures(text, ONE)


def _lines(keep, text=TEXT) -> str:
    return "".join(ln for ln in text.splitlines(keepends=True) if keep(ln))


def _with(*lines, text=TEXT) -> str:
    return text + "".join(f"[2026-12-19 13:40:33 TP3 PID27004] {ln}\n" for ln in lines)


def _swapped(old: str, new: str, rank=None, text=TEXT) -> str:
    """The log with ``old`` replaced by ``new`` in every rank's line (or ``rank``'s)."""
    out, hit = [], 0
    for ln in text.splitlines(keepends=True):
        if old in ln and (rank is None or f" TP{rank} " in ln):
            ln, hit = ln.replace(old, new), hit + 1
        out.append(ln)
    assert hit, old
    return "".join(out)


def test_a_servers_own_startup_lines_pass():
    assert _failures(TEXT) == []
    # every line of the file is one the judgement reads, and each kind it requires
    # is there on the ranks that say it
    assert len(TEXT.splitlines()) == 202
    for words, ranks, _ in REQUIRED.values():
        assert TEXT.count(words) == ranks, words


@pytest.mark.parametrize("name", REQUIRED)
def test_the_log_without_a_line_it_requires_fails(name):
    words, _, said = REQUIRED[name]
    bad = _failures(_lines(lambda ln: words not in ln))
    assert any(said in b for b in bad), bad


@pytest.mark.parametrize("name", [n for n in REQUIRED if n not in ON_ANY_RANK])
def test_the_log_without_one_ranks_line_fails(name):
    words, ranks, said = REQUIRED[name]
    # (rank 0 says the Markov block's line, and SGLang's of the proposal)
    rank = 5 if ranks == RANKS else 0
    bad = _failures(_lines(lambda ln: not (words in ln and f" TP{rank} " in ln)))
    assert any(said in b for b in bad), bad


@pytest.mark.parametrize("said", sl.FELL_BACK)
def test_a_fallbacks_line_fails(said):
    bad = _failures(_with(f"monokernel deepseek_v4_hip: {said} of layer 3"))
    assert f"a fallback's line: {said!r}" in bad


def test_sglangs_embedding_on_every_rank_fails():
    """The draft's embedding launch falls back by itself -- one rank does not read its
    shard, and every rank runs SGLang's embedding --, and the stages keep their
    launches: every line the check requires is still there, so the fallback's own
    line has to fail it."""
    said = "draft embedding: SGLang's runs on every rank ({})"
    lines = [
        said.format("another rank does not read its shard")
        if rank < RANKS - 1
        # (the rank whose shard holds a padded row)
        else said.format("NotImplementedError: vocab padding 1 / added vocab 0")
        for rank in range(RANKS)
    ]
    text = TEXT + "".join(
        f"[2026-12-19 13:40:20 TP{rank} PID{27001 + rank}] {line}\n"
        for rank, line in enumerate(lines)
    )
    assert _failures(text) == ["a fallback's line: \"draft embedding: SGLang's runs\""]


@pytest.mark.parametrize("model", ["target verify", "draft"])
@pytest.mark.parametrize(
    "instead",
    [
        "is SGLang's build by design (this model's steps are not routed)",
        "is SGLang's build by design (step not served by the monokernel forward)",
        "keeps SGLang's build (disagreed at the first call)",
    ],
)
def test_a_graph_of_one_request_that_holds_sglangs_metadata_build_fails(model, instead):
    """A graph of one request is the covered width: SGLang's build there is a
    fallback, whether the line calls it one or not, and the failure says why."""
    old = META.format(model, 1, "captures the fused build (one launch)")
    bad = _failures(_swapped(old, META.format(model, 1, instead), rank=6))
    assert any(
        b.startswith(f"7 of 8 rank(s) said that the {model} graph of 1 request(s)")
        and b.endswith(f"said instead: {instead}")
        for b in bad
    ), bad


@pytest.mark.parametrize(
    "instead, said",
    [
        # the factory's reasons to keep SGLang's block at every batch size
        (
            "DSpark draft: SGLang's Markov block runs (a greedy draft)",
            "SGLang's Markov block runs at every batch size (a greedy draft)",
        ),
        (
            "DSpark draft: SGLang's Markov block runs (the launch disagrees with "
            "SGLang at every served batch size)",
            "SGLang's Markov block runs at every batch size (the launch disagrees",
        ),
        # one batch's line: batch one is the covered width
        (
            "DSpark draft: SGLang's Markov block runs at batches [1] (1 rows: 3 step "
            "logits differ from SGLang's)",
            "SGLang's Markov block runs at batches [1] (1 rows: 3 step logits",
        ),
    ],
)
def test_sglangs_markov_block_at_one_request_fails(instead, said):
    bad = _failures(_swapped(MARKOV, instead))
    assert "no rank said that the sampled Markov block runs in one launch" in bad
    assert any(b.startswith(said) for b in bad), bad


def test_a_markov_launch_that_does_not_serve_one_request_fails():
    bad = _failures(_swapped("batch sizes [1]", "batch sizes [2]"))
    assert bad == [
        "the sampled Markov block is one launch at batch sizes [2], not at [1]"
    ]


def test_sglangs_own_proposal_is_no_fallback():
    """SGLang's line without the suffix: it handed no draft sampler over and runs its
    own block, by its own decision. The log passes without the launch's line, and
    fails where a rank says that the launch runs the block all the same."""
    own = _swapped(HANDED, PROPOSAL + ".")
    assert _failures(_lines(lambda ln: MARKOV not in ln, own)) == []
    (bad,) = _failures(own)
    assert bad == (
        "a rank said that the sampled Markov block runs in one launch at batch sizes "
        "[1], and SGLang's line says that its own proposal runs"
    )


def test_a_larger_batch_that_stays_sglangs_passes():
    """Past the covered width a graph is SGLang's by design, and says so."""
    # the file's own lines of the graphs of 2 to 8 requests, both models, every rank
    assert TEXT.count("is SGLang's build by design (batch ") == 2 * 7 * RANKS
    # a Markov block that is one launch at one request and SGLang's at two
    two = "DSpark draft: SGLang's Markov block runs at batches [2] (2 rows: tokens differ)"
    assert _failures(_with(two)) == []
    # ... or one launch at both, with the metadata launch in a graph of two requests
    both = _swapped("batch sizes [1]", "batch sizes [1, 2]")
    both += f"[2026-12-19 13:40:21 TP0 PID27001] {META.format('draft', 2, 'captures the fused build (one launch)')}\n"
    assert _failures(both) == []


@pytest.mark.parametrize(
    "old, new, said",
    [
        # a captured step holds exactly its launches
        ("post 61 of 61, pre 1 of 1", "post 60 of 61, pre 1 of 1", "post launches of"),
        # the eager first step makes them all, and more
        (
            "post 121 of 61",
            "post 59 of 61",
            "post launches of the first eager step: 59 of 61",
        ),
        # a layer handed back to SGLang's own forward, a pair left out
        ("pre 1 of 1", "pre 1 of 1, own forward ran 2", "own forward ran"),
        ("nextPre 60 of 60", "nextPre 59 of 59", "step's launches"),
        # a step of two requests is not routed
        ("step of 1 x 7 rows made", "step of 2 x 7 rows made", "step of 2 requests"),
        # what a rank serves: every layer, the check at the first step, no hook
        ("layers 0-60 (61 of 61)", "layers 0-59 (60 of 61)", "a rank serves"),
        ("check: first", "check: every", "a rank serves"),
        ("hooks set: none", "hooks set: SGLANG_AMD_MONO_CHECK=1", "a rank serves"),
    ],
)
def test_a_rank_that_made_other_launches_fails(old, new, said):
    bad = _failures(_swapped(old, new, rank=2))
    assert any(said in b for b in bad), bad


# ---------------------------------------------------------------------------------
# Both covered widths. ``data/deepseek_v4_startup_log_two_requests.txt``: the 258 lines
# the judgement reads of a server whose verify steps of one request and of two run the
# launches (the same recipe, MI355X, TP8, cut from the server's log as the other
# file's lines are). That server ran on 2026-12-18, an earlier revision of the
# two-request launches. A server of this revision prints the same lines where SGLang
# hands the draft's sampler over, as that server's did: cut the same way from its log
# they are these 258, each once, with every line's date, time and process id set
# aside; only the order in which the ranks' lines interleave differs.
# The judgement's own default asks for both widths.
# ---------------------------------------------------------------------------------
TWO = (DATA / "deepseek_v4_startup_log_two_requests.txt").read_text()
MARKOV_OF_TWO = (
    "DSpark draft: the sampled Markov block in one launch at batch sizes [1, 2]"
)
# what the judgement requires of the steps of two requests, beside the lines of one
# request (``REQUIRED``): (words that only that line has, the ranks that say it, words
# of the failure when it is missing)
REQUIRED_OF_TWO = {
    "SGLang's line of the routed steps": (
        sl.RUNS + "[1, 2] x 7 tokens",
        RANKS,
        "runs the verify steps of [1, 2]",
    ),
    "what a rank serves": (
        "verify steps of 2 x 7 rows: pre and post",
        RANKS,
        "lines of what the ranks serve",
    ),
    "the first layer left to SGLang by design": (
        sl.BY_DESIGN.format(batch=2),
        RANKS,
        "first layer is SGLang's by design",
    ),
    "the draft's kernels built": (
        sl.DRAFT_BUILT.format(batches=[1, 2]),
        RANKS,
        "built the draft's kernels at batches [1, 2]",
    ),
    "the draft's kernels in the graph": (
        sl.DRAFT_RUNS.format(batch=2),
        RANKS,
        "the draft's steps of 2 request(s) run the draft kernels",
    ),
    "the first eager step": (
        "the first eager step of 2 x 7 rows",
        RANKS,
        "said their first eager step of 2 request(s)",
    ),
    "the first captured step": (
        "the first captured in a graph step of 2 x 7 rows",
        RANKS,
        "said their first captured in a graph step of 2 request(s)",
    ),
    "the metadata launch in the target's graph": (
        META.format("target verify", 2, "captures the fused build"),
        RANKS,
        "the target verify graph of 2 request(s) captured the fused metadata build",
    ),
    "the metadata launch in the draft's graph": (
        META.format("draft", 2, "captures the fused build"),
        RANKS,
        "the draft graph of 2 request(s) captured the fused metadata build",
    ),
    "the sampled Markov block's launch": (MARKOV_OF_TWO, 1, "sampled Markov block"),
}
# the lines of one request that such a server says in other words: once for both
# batches (``REQUIRED_OF_TWO`` has them)
SAID_FOR_BOTH = (
    "SGLang's line of the routed steps",
    "the draft's kernels built",
    "the sampled Markov block's launch",
)


def test_a_two_request_servers_own_startup_lines_pass():
    assert sl.BATCHES == (1, 2) and sl.failures(TWO) == []
    assert len(TWO.splitlines()) == 258
    for words, ranks, _ in REQUIRED_OF_TWO.values():
        assert TWO.count(words) == ranks, words
    # ... and it says the lines of one request as the other server does
    for name, (words, ranks, _) in REQUIRED.items():
        if name not in SAID_FOR_BOTH:
            assert TWO.count(words) == ranks, words


@pytest.mark.parametrize("name", REQUIRED_OF_TWO)
def test_the_two_request_log_without_a_line_it_requires_fails(name):
    words, _, said = REQUIRED_OF_TWO[name]
    bad = sl.failures(_lines(lambda ln: words not in ln, TWO))
    assert any(said in b for b in bad), bad


@pytest.mark.parametrize("name", [n for n in REQUIRED_OF_TWO if n not in ON_ANY_RANK])
def test_the_two_request_log_without_one_ranks_line_fails(name):
    words, ranks, said = REQUIRED_OF_TWO[name]
    rank = 5 if ranks == RANKS else 0  # (rank 0 says the Markov block's line)
    text = _lines(lambda ln: not (words in ln and f" TP{rank} " in ln), TWO)
    bad = sl.failures(text)
    assert any(said in b for b in bad), bad


@pytest.mark.parametrize("name", [n for n in REQUIRED if n not in SAID_FOR_BOTH])
def test_the_two_request_log_without_a_line_of_one_request_fails(name):
    """The steps of one request are held on such a server as on the other."""
    words, _, said = REQUIRED[name]
    bad = sl.failures(_lines(lambda ln: words not in ln, TWO))
    assert any(said in b for b in bad), bad


@pytest.mark.parametrize("said", sl.FELL_BACK)
def test_a_fallbacks_line_fails_the_two_request_log(said):
    line = f"monokernel deepseek_v4_hip: {said} of layer 3"
    assert f"a fallback's line: {said!r}" in sl.failures(_with(line, text=TWO))


def test_a_server_of_one_request_a_step_does_not_pass_for_both_widths():
    """Asked for both widths, the log of a server that runs the launches at one request
    a step alone lacks every line of a step of two."""
    bad = sl.failures(TEXT)
    for _, _, said in REQUIRED_OF_TWO.values():
        assert any(said in b for b in bad), (said, bad)


def test_a_two_request_servers_steps_of_two_are_not_one_request_servers():
    """Asked for one request a step alone, the same lines are a server that routed
    steps of another batch: what it serves there and what those steps launched."""
    bad = sl.failures(TWO, ONE)
    assert any(b.startswith("a rank serves steps of 2 requests") for b in bad), bad
    for how in ("eager", "captured in a graph"):
        assert f"the first {how} step of 2 requests made span launches" in bad


def test_past_two_requests_a_graph_is_sglangs_by_design():
    # the file's own lines of the graphs of 3 to 8 requests, both models, every rank
    assert TWO.count("is SGLang's build by design (batch ") == 2 * 6 * RANKS
    block = "DSpark draft: SGLang's Markov block runs at batches [{}] ({} rows: tokens differ)"
    assert sl.failures(_with(block.format(3, 3), text=TWO)) == []
    # ... but two requests are a covered width: SGLang's block there is a fallback
    assert sl.failures(_with(block.format(2, 2), text=TWO)) == [
        "SGLang's Markov block runs at batches [2] (2 rows: tokens differ)"
    ]


def test_sglangs_own_proposal_is_no_fallback_at_both_widths():
    """As at one request a step: where SGLang's line says that its own proposal runs,
    the log passes without the launch's line and fails with it."""
    own = _swapped(HANDED, PROPOSAL + ".", text=TWO)
    assert sl.failures(_lines(lambda ln: MARKOV_OF_TWO not in ln, own)) == []
    (bad,) = sl.failures(own)
    assert bad.startswith(
        "a rank said that the sampled Markov block runs in one launch at batch sizes "
        "[1, 2]"
    )


@pytest.mark.parametrize(
    "old, new, said",
    [
        # a rank serves every layer but the model's first, and no launch that runs
        # the next layer's pre
        ("layers 1-60 (60 of 61)", "layers 2-60 (59 of 61)", "a rank serves"),
        ("pre in layers none (0)", "pre in layers 1-59 (59)", "a rank serves"),
        # a step makes a pre and a post launch a served layer, the first eager step
        # too (no launch stands in for two there), and no launch of another kind
        ("pre 60 of 60", "pre 59 of 60", "pre launches of"),
        (
            "post 60 of 60, pre 60 of 60",
            "nextPre 59 of 59, post 60 of 60, pre 1 of 1",
            "step's launches",
        ),
    ],
)
def test_a_rank_that_made_other_launches_at_two_requests_fails(old, new, said):
    bad = sl.failures(_swapped(old, new, rank=2, text=TWO))
    assert any(said in b for b in bad), bad
