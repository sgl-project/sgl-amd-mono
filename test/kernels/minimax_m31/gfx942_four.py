# SPDX-License-Identifier: Apache-2.0
"""The FFN half layer of MiniMax-M3.1-Flash on four cards (TP4), a candidate against
SGLang's own ops: one process a rank, rank r on cuda:r.

    python3 test/kernels/minimax_m31/gfx942_four.py --candidate ref|neg:<name>|<module or file.py>:<callable>
        [--widths 8,16,24,32] [--kinds randn,wide] [--checks compare,twice,rows,graph]
        [--weights random|real --layer N] [--criterion bytes|exact:<slack>] [--seed N]
        [--expect-reject TEXT] [--fault RANK:SITE:AFTER --deadline SECONDS] [--log NAME]
        [--fault RANK:SITE:AFTER --stop 1 --failstop] [--lag MODE[:POINT]]

By default every stage is held to SGLang's bytes, as the launches are declared (the
spec's numerics are bitwise), and a run makes the compare, twice, rows and graph checks
(``--single``: no graph; ``--inputs real:<dir>``: compare and twice, the others on
request). A stage that only reorders SGLang's sums has to be asked for: ``--criterion
exact:<slack>`` (the routed experts), ``--logits within`` (the router's scores),
``--attn exact`` (a whole layer's attention).

``--segment ffn`` (the default): the FFN half layer; ``--segment layer``: a whole layer,
the attention half in front of it (see "The whole layer" below); ``--segment dense``:
the FFN half of a layer whose MLP is dense (see "The dense half layer" below);
``--segment span``, ``last`` and ``entry``: what one launch a layer takes, at a layer,
at the step's end and at its start (see "The span of one launch a layer" below).

The half layer, as the model runs it from a rank's attention output (bf16 [rows, 2048])
and the residual (bf16 [rows, 6144]): o_proj (block FP8) -> the TP all-reduce -> the
residual add and Gemma norm -> the router's scores and gate -> the rank's routed
experts (MXFP4, W4A16) -> + the rank's shared-expert output -> the TP all-reduce. The
shared expert's output is an input here (a rank's own, bf16 [rows, 6144]); with
``--shared computed`` it is the half layer's to compute (the rank's block-FP8 MLP on
the normed rows), ``i.shared`` is None and the candidate returns ``shared``, compared
by bytes with SGLang's MLP on the candidate's normed rows.

The reference runs SGLang's ops on every rank, the two all-reduces through AITER's
CustomAllreduce on the four cards. A candidate is ``build(ctx) -> object`` with

    step(i) -> {"out", "res_out", and what it can show of "xn", "logits", "ids",
                "weights", "y", "routed"}   i: attn, residual, shared, slots (int64)
    errors() -> {name: word}                 sticky error words, all zero when clean
    capture()                                (optional) a context manager around a
                                             CUDA graph capture of step
    close()

It keeps every launch object it built until ``close()``: the graph check replays a
graph of ``step`` after ``step`` returned, and a launch object that is freed takes its
kernels with it.

``ctx``: rank, device, group (the gloo group of the four ranks), widths, weights (this
rank's: oproj, norm_w, gate, bias, raw, method: the objects of gfx942_stock), stock (the
reference of this rank), fault, deadline.

Every run also counts the rows whose experts are SGLang's (``FOUR experts identical``:
the ids in SGLang's order, as a set, and with the weights' bytes; the rows that differ
with the gap between SGLang's 4th and 5th score). A count, not a record: a row that
picks another expert does not fail the run by that.

What is compared, every rank on its own card (records ``<check>|w<rows>|<kind>|...``):

  res_out   bytes against SGLang's (the first all-reduce in rank order, + residual)
  xn        bytes against SGLang's norm
  logits    the bytes of SGLang's scores on the candidate's xn, and every row must
            pick SGLang's experts in SGLang's order with the bytes of SGLang's
            weights, end to end (``experts``, a record). ``--logits within`` (a router
            that does not sum in SGLang's order): within (6144 - 1) f32 roundings of
            the exact sum over the candidate's xn, and the experts are a count
  ids, weights   bytes against SGLang's gate on the candidate's own logits
  routed    this rank's routed experts on the candidate's own xn and route: the bytes
            of SGLang's routed experts, and ``out`` also the bytes of SGLang's own
            output, end to end (``out|sglang``); on a special step with a NaN for a NaN
            of any bits, like the other stages. ``--criterion exact:<slack>`` (a stage
            that only reorders SGLang's sums; the slack for one is 1.001): held
            to the exact f64 sum instead: its error is at most SGLang's times the
            slack, and its distance to SGLang's at most the two errors added. With
            ``--seeds 8`` or more (a gate run: that many inputs a width and kind, the
            other checks on the first) the slack is no longer a step's to hold: over
            every step of the four ranks, the median of candidate / SGLang, the
            largest, and the share of steps above the slack are held to ``--stat``
            (``FOUR STAT``); a step alone only to the largest
  y         (the routed experts by bytes) a row's four routed products, f32 [rows, 4,
            6144] in the order of ``ids``: the bytes of what SGLang's method hands
            its own reduce, taken from that call (``gfx942_stock.experts_picks``).
            ``y|sum`` holds what was taken to be that: SGLang's four, added in the
            order of ``ids`` and rounded once, are the bytes of its output. One level
            below ``routed``: products summed in another order that round to the
            same bf16 show here
  out       bytes against bf16(((P0 + P1) + P2) + P3) in f32, P the four ranks'
            bf16(routed + shared) of the candidate; and the same bytes on every rank
  twice     the same step again: the same bytes
  rows      a request's rows alone (8 rows) and inside wider steps at other places: the
            same bytes. ``--rows-groups 8,16/24,32``: within groups of widths instead, a
            group's first width against its others (a whole layer whose attention
            follows SGLang's split of each width: 16 parts a row at 8 and 16 rows, 8 at
            24 and 32, so its rows are the same bytes only inside a group)
  graph     a CUDA graph captured on one step a width, replayed on that step and then
            on ``--replays`` more (other requests, the captured ones again, both mixed
            at other places), their inputs copied into the tensors the graph was
            captured on. Every replay: all the step returned against SGLang's own ops
            run eagerly on the step's inputs (the records of ``compare``), and against
            the candidate's own eager step: the same bytes. A segment with a context:
            nothing is put back between the steps (SGLang's ops write caches of their
            own, held to the graph's whole after every step), and a request that comes
            again has kept 3, then 8 rows of its step before: its prefix is longer, its
            inputs are new, and its rows attend to rows an earlier replay wrote
  special   (on request, ``--segment ffn``) the step's last request with inputs that
            are not regular (a NaN, a NaN with a payload, +-Inf,
            values near the top of bf16, zeros, negative zeros, subnormals; in rank 1's
            attention output, in the residual, in rank 2's shared output): the stages
            declared bitwise by bytes with a NaN for a NaN of any bits (AITER's
            all-reduce writes its own), the scores and the routed sum by where their
            NaN and Inf are and, on what is finite in SGLang's, by their criteria; the
            other requests' rows by bytes against the regular step
  fault     (``--fault``, built with stop=False) the wait SITE of rank RANK stalls once
            AFTER launches ran: before it every word is zero; the stalled step ends
            within the deadline and leaves the stalled rank a deadline word; after one
            more step every rank holds an error word (a rank that needed nothing more
            from the stalled one finishes that step and meets the failure at its next
            wait)

  failstop  (``--fault ... --failstop``; with ``--stop 1`` the launches are the served
            ones, whose failed wait stops the launch with a fault at address 0: NOT for
            a shared card) the same stall, judged by the rank processes: after it no
            rank may finish two more steps, and every rank's process must end within
            the deadline (twice it for a rank that finished the stalled step). The
            launcher prints ``FAILSTOP`` lines; with ``--stop 0`` the launches run on,
            so that run must FAIL: the negative control of this judge. The steps are
            the half layer's, or with ``--segment span``, ``last`` or ``entry`` that
            launch's on the first of ``--contexts``; with ``--tp 1`` the one rank is a
            process of its own (``--fault 0:SITE:AFTER``).

Every run also notes the wall time of its eager steps on rank 0 (``FOUR NOTE steps``:
SGLang's own ops, the candidate, the candidate it is held against), each from an idle
card to an idle card. It is no record: what a step costs the host (a launch's call
beside its kernels) is read from it beside another tree's run of the same check.

The whole layer (``--segment layer``, ``--contexts edge,30000``): from the previous half
layer's summed output and the residual (bf16 [rows, 6144]) and the requests' committed
context in the three caches: the residual add and input norm -> the fused q / k / v +
index projection -> the q / k norms, RoPE and the cache write -> the block selection ->
the attention over the selected blocks -> the FFN half above, its shared expert
computed (the rank's block-FP8 MLP on the normed input). ``i`` then holds ``value``,
``residual``, ``step`` (gfx942_cases.Step: positions, out_cache_loc, seq_lens,
req_pool_indices, row_seq_lens, row_req, req_to_token) and ``pools`` (this run's
``k``, ``v``, ``idx_k``, which the candidate writes), and the candidate also returns
what it can show of ``res_new``, ``q``, ``idx_q``, ``topk_idx`` (int32 [rows, 16]),
``attn``, ``shared``.
Every stage is judged on the candidate's own output of the stage before it:

  res_new, q, idx_q, state:k / v / idx_k   bytes against SGLang's front on the same input
  topk_idx  bytes against SGLang's selection on the candidate's index q and caches
  attn      the bytes of SGLang's attention on the candidate's q, caches and blocks.
            SGLang splits a row's attention one way at 8 and 16 rows and another at 24
            and 32, so its own attention is not row independent across 16 -> 24 rows:
            the rows check of this segment is made inside 8,16 and inside 24,32 unless
            told otherwise (``--rows-groups``). ``--attn exact`` (a core with a split
            of its own): held to the exact f64 attention over the candidate's q, caches
            and blocks instead: its error at most SGLang's, and its distance to
            SGLang's at most the two errors added
  shared    bytes against SGLang's MLP on the candidate's normed input
  and the FFN half's records, from the candidate's ``attn`` and ``res_new``

The dense half layer (``--segment dense``; the target's layers 0 to 2 and the draft's
layers, ``--weights real --layer 0`` or ``d0``): o_proj -> the TP all-reduce -> the
residual add and Gemma norm -> the rank's dense MLP (block-FP8 gate_up, the clamped
SwiGLU, block-FP8 down) -> the TP all-reduce. Every stage is bitwise:

  res_out, xn   bytes against SGLang's
  partial   this rank's MLP output, bytes against SGLang's MLP on the candidate's xn
  out       bytes against bf16(((P0 + P1) + P2) + P3) of the candidate's partials, the
            same bytes on every rank, and the bytes of SGLang's own output end to end
            (``out|sglang``)
  twice, rows, graph, special (rank 1's attention output, the residual), fault: as above

The candidate's ``step(i)`` returns ``out``, ``res_out`` and what it can show of ``xn``
and ``partial`` (or ``smid``, its MLP's SwiGLU output, where the launch adds the MLP's
output into the inter-card sum itself); ``i.shared`` is None. ``ctx.weights``: oproj, norm_w, dgu, ddn. In
random weights ranks 0 and 2 hold one gate_up and opposite down projections 2**17
above the others' (the same bytes with every sign flipped), so their partials cancel
exactly and the last all-reduce depends on the order of its sum in every step.

``--single`` runs the four ranks as four threads on one card (one at a time, meeting
where the ranks exchange tensors) with the all-reduce as what AITER's was measured to
be, bf16 of the f32 sum in rank order: the check on itself (``ref``, ``neg:<name>``)
without four cards. It takes no other candidate and no ``graph``.

The span of one launch a layer (``--segment span``, ``--contexts edge,30000``): a
layer's attention over its selected blocks and its FFN half, then the NEXT layer's
front and block selection. ``i`` holds ``q`` (bf16 [rows, 2048]), ``topk`` (int32
[rows, 16]: SGLang's selection for the layer), ``residual``, ``step`` and ``pools``:
the layer's ``k`` and ``v`` (read: the step's rows are in them, and the candidate
leaves them as they are) and the next layer's ``k2``, ``v2``, ``idx_k2`` (the same
slots, other values; the step's rows are the candidate's to write). The weights are
the layer segment's, the front's being the next layer's (``--weights real --layer
N``: those of layer N + 1); ``--dense``: the layer's MLP is the dense one (the
target's layers 0 to 2; the dense segment's weights and records). The rows check is
within ``--rows-groups 8,16/24,32`` unless told otherwise. The candidate returns ``attn``, the FFN half's outputs,
and ``res_new``, ``q``, ``idx_q``, ``topk_idx`` of the next layer. Every stage on the
candidate's own output of the stage before:

  attn      the bytes of SGLang's attention on ``q``, the caches and ``topk``
            (``--attn exact``: held to the exact attention instead)
  the FFN half's records, from the candidate's ``attn`` and the step's residual
  res_new, q, idx_q, state:k2 / v2 / idx_k2   bytes against SGLang's front on the
            candidate's ``out`` and ``res_out``
  state:k / v   the layer's caches: the bytes they had
  topk_idx  bytes against SGLang's selection on the candidate's index q and caches
  twice, rows, graph   also on ``res_new``, ``q`` and ``topk_idx``
  special   the step's last request with values that are not regular in its q, in its
            residual (every rank the same), or in the newest committed key or value
            of it in the layer's caches: the attention by SGLang's bytes, the FFN
            half as its special check holds it, the next layer's residual, q, index
            q, caches and blocks by bytes, and the other requests' rows the bytes
            they have without the values; with ``--against`` the two candidates'
            bytes on these steps too

The last layer (``--segment last``, one launch for the step's end): a span's attention
and FFN half, then the model's norm in place of a next layer's front. ``i`` holds
``q``, ``topk``, ``residual``, ``step`` and ``pools`` (the layer's ``k`` and ``v``,
read) and ``tail`` = ``"final"``; ``ctx.weights`` is the MoE half layer's with
``norm_final`` (bf16 [6144]; ``--weights real --layer 59``: the checkpoint's last layer
and the model's ``norm.weight``). The candidate returns ``attn``, the FFN half's
outputs, ``res_new`` (the residual after the last add: what the draft model reads) and
``hidden`` (the model's normed output):

  attn, the FFN half's records   as a span's
  res_new, hidden   bytes against SGLang's final norm (``final_norm_pair``: its
            GemmaRMSNorm on the pair) on the candidate's ``out`` and ``res_out``
  state:k / v   the layer's caches: the bytes they had
  twice, rows, graph   on ``out``, ``res_out``, ``res_new`` and ``hidden``
  special   a span's cases (q, the residual, the newest committed key or value)

The entry (``--segment entry``, one launch for the step's start): the tokens'
embeddings, then layer 0's front and block selection. ``i`` holds ``input_ids`` (int64
[rows]: the step's tokens, some at the bounds of the ranks' shards), ``step``,
``pools`` (layer 0's ``k``, ``v``, ``idx_k``: the step's rows are the candidate's to
write) and ``head`` = ``"entry"``; ``ctx.weights``: ``embed`` (this rank's rows of the
token embeddings as SGLang's loader leaves them: bf16 [rows a rank, 6144], the shard's
rows, then zeros), ``shard`` (SGLang's ``VocabParallelEmbeddingShardIndices`` of the
rank), ``vocab``, ``per_rank``, and layer 0's ``norm_in``, ``qkv``, ``qk_norms``,
``rope``. Random weights: 4000 tokens, 1008 rows a rank, the last rank's shard short;
``--weights real``: the checkpoint's 200064 tokens, 50016 a rank (four ranks only).
The candidate returns ``res_new`` (the embeddings: layer 0's residual), ``q``,
``idx_q`` and ``topk_idx``:

  res_new   bytes against SGLang's lookup of the rank's shard (its fused kernel: zeros
            for a token of another rank's shard) summed by the all-reduce; and the
            same bytes on every rank
  q, idx_q, state:k / v / idx_k   bytes against SGLang's layer-0 front (the input norm
            without a residual) on the candidate's own embeddings
  topk_idx  bytes against SGLang's selection on the candidate's index q and caches
  twice, rows, graph   on ``res_new``, ``q`` and ``topk_idx``; no special check (the
            step's inputs are tokens)

``--against <candidate>`` builds a second candidate beside the first and gives both the
same steps: every tensor the two return, and the rows a whole layer wrote into its
caches, must be the same bytes (records ``same|w<rows>|<kind>|<name>``; a tensor only
one of them returns fails). It is how a layer run as ONE launch is held to the same
layer run as its launches one after the other, whatever each is held to against
SGLang: ``--candidate <one launch> --against <the launches>``.

``--tp 1`` runs the check with ONE rank on one card: the same
program, the candidate built for a single rank (``ctx.tp`` is 1: a launch's TP1 key on
this rank's shard of the weights, its all-reduces over one rank), SGLang's half layer
with the all-reduce of one rank (bf16 of the f32 of a bf16: the same bytes). It is how
a candidate goes before it may run on four cards (a new key first on one card, with
the same script): every check but the ones that need more
than one rank (``wide`` inputs, the negatives of the ranks' sum, a capture's inputs).

``--inputs real:<directory>`` (``--segment ffn --weights real --layer N``, N a MoE layer
of the capture) takes the steps a server captured (the files gfx942_real.py lists,
verified with it): every rank its own ``attn.out`` and ``ffn.shared`` of the layer,
the residual ``front.res_new``; a scenario a captured step (``real.s<step>``), at the
widths the capture holds; ``graph`` replays the capture's next step and this one in
turn; no ``rows``.
With ``--segment layer`` (a layer the capture holds ``_prefix`` files of): the layer's
captured input ``front.value`` and ``front.residual``, the step's metadata, and the
requests' captured context as this run's caches, the step's own rows blanked for the
front to write; ``compare`` and ``twice`` only.

``--pool P`` (random weights, a MoE half layer) raises the router's correction bias of
P experts, the same on every rank, so that every row picks its 4 among them: experts
with many rows of a step (4: every row on the same 4 experts; 6, 9, 19: experts of 3
to 14 rows), which a launch whose slots hold a bounded number of an expert's rows
splits or runs another way. Every run prints how many rows SGLang's picks give the
experts (``FOUR slots``).

``--ties`` (random weights, a MoE half layer) makes router scores tie: experts 20 and
84 hold one router row and the correction bias 4, experts 10, 12, 67 and 74 another
row and the bias 2, the same on every rank. A sigmoid is between 0 and 1, so every
row ranks the pair first, the four behind it and every other expert below them, and
scores a group's experts alike: SGLang's ranks 1 and 2 tie, and so do 3 to 6, across
the end of the top 4. SGLang's router gives a tie to the lower expert, so every row's
experts are 20, 84, 10, 12 in this order (``ties``, a record a step: SGLang's own
scores on the candidate's normed rows tie as built, and its own router picks these).
The candidate is held as in any run, its scores, experts and weights by SGLang's
bytes. (The numbers suit a router that looks at experts e and e + 64 together: each
group holds such a pair, and the first of the four it comes to, 67, is not one of
their two lowest.)

``wide`` inputs put ranks 0 and 2 2**17 above the others with opposite signs (the same
o_proj on both in random weights, opposite attention outputs; opposite shared outputs),
so both all-reduces depend on the order of their sum. The run passes when every rank's
records all pass and none is missing; with ``--expect-reject TEXT`` when a record whose
key holds TEXT failed on content and none on a shape or an exception.

A rank makes a fence (``gfx942_guard``) and hands it to the candidates as
``ctx.fence``. A candidate that puts its launches' buffers into it wraps every launch
of an eager step in a look (its ``looks`` a step) and gives ``replaying`` for the look
around a graph's replay; the rank announces the looks its plan comes to
(``planned_looks``) ahead of the first step and settles the fence's two records
(``guard.planted``, ``guard.looks``) after the last; a run that expects a rejection
fails when one of the two fails and is not the record it expects. No fence with
``--fault``, and none where no candidate took it.

``--lag MODE[:POINT]`` (``--segment span``, a MoE layer's ONE launch) has the candidate
build the launch under test with ``WholeBuild.lag_reads`` MODE: a wave of a workgroup
reads late at the points where a barrier keeps the next round's stores off what the
round reads (``gfx942/sync.LAG_POINTS``; POINT: at that one alone). 1: the read is
late and every record passes as without it. 2: the barrier after the read is left
out as well, so the late wave reads the next round's: with ``--expect-reject``. A
candidate that built no such launch ends the run.

``--out DIR`` keeps every rank's log and records there (``<--log>.rank<r>.log`` and
``.json``; a ``--failstop`` run's ``.marks`` and ``<--log>.failstop.json``). Without it
they go to a temporary directory that is removed when the run ends: what a run prints
is its verdict, each rank's counts and the first records that failed.
"""

import argparse
import atexit
import contextlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_gfx942 as K  # noqa: E402
import gfx942_cases as C  # noqa: E402
import gfx942_guard as GD  # noqa: E402
import gfx942_judge as J  # noqa: E402
import gfx942_segments as G  # noqa: E402
import gfx942_stock as S  # noqa: E402

TP, REQ = 4, 8
ATTN_K = S.FP8_LINEARS["o_proj"][1]
# requests of a step -> their order (request 0 at another place in every width); a
# graph is replayed on other requests
ORDERS = {1: [0], 2: [1, 0], 3: [2, 0, 1], 4: [3, 1, 0, 2]}
OTHERS = {n: list(range(4, 4 + n)) for n in ORDERS}
# the steps a captured graph is replayed on after the captured one: other requests, the
# captured ones again, both mixed at other places (a capture's steps go by a set's
# first request, so the sets take turns above and below 4)
REPLAYS = {
    1: ([4], [0], [4]),
    2: ([4, 5], [1, 0], [5, 1]),
    3: ([4, 5, 6], [2, 0, 1], [6, 0, 4]),
    4: ([4, 5, 6, 7], [3, 1, 0, 2], [6, 0, 5, 3]),
}
# the rows a request keeps of the first and of the second step it is in: its prefix
# grows by them, and the next step it is in attends to them as a replay wrote them
KEPT = (3, 8)
ROOM = sum(KEPT)  # the positions such a world holds past a request's first 8 rows
# the tensors of a step that a captured graph reads from fixed buffers
STEP_FIELDS = ("attn", "residual", "shared", "value", "q", "topk", "input_ids")
CHECKS = ("compare", "twice", "rows", "graph", "special")
KINDS = ("randn", "wide")
# the special check's cases: a tensor (of one rank, or every rank's) and what goes into it
SPECIAL_TARGETS = ("attn@1", "residual", "shared@2")
# --segment dense: what a step is held to, and the negatives that have a dense form
DENSE_COMPARED = (
    "res_out",
    "xn",
    "partial",
    "out",
    "out|sglang",
    "res_out|ranks",
    "out|ranks",
)
DENSE_NEGATIVES = ("order", "skew", "rowdep", "coarse", "eatnan")
# those of a span's attention, front and selection: whatever its layer's MLP
SPAN_NEGATIVES = ("blocks", "stalekv", "wrotekv", "coarseattn")
# --segment last (a span whose tail is the model's norm): what a step hands on, and
# the negatives of its attention and its norm
LAST_FINALS = ("out", "res_out", "res_new", "hidden")
# --segment entry (the tokens' embeddings, then layer 0's front and selection)
ENTRY_FINALS = ("res_new", "q", "topk_idx")
ENTRY_COMPARED = (
    "res_new",
    "res_new|ranks",
    "q",
    "idx_q",
    "state:k",
    "state:v",
    "state:idx_k",
    "topk_idx",
)
ENTRY_NEGATIVES = ("blocks", "stalekv", "unmasked", "skewemb")
# the graph check's own (any segment), and the negatives that need no second rank
GRAPH_NEGATIVES = ("frozen", "carried")
TP1_NEGATIVES = (
    "blocks",
    "stalekv",
    "pick",
    "logit",
    "expert",
    "higher",
    "frozen",
    "carried",
)
# random weights: a vocabulary whose last shard is short (4032 rows with its padding,
# 1008 a rank of four, the last rank's last 32 rows zeros)
SMALL_VOCAB = 4000
LAST_NEGATIVES = ("coarseattn", "finalnorm")
GATE_SEEDS = 8  # inputs a width and kind from which the routed experts are judged by their statistics
POOL_BIAS = 4.0  # --pool: what the pool's experts' correction bias is raised by
# --ties: (experts that hold one router row and one correction bias, that bias)
TIES = (((20, 84), 4.0), ((67, 10, 74, 12), 2.0))
TIES_PICKS = (20, 84, 10, 12)  # SGLang's experts of every row: a tie to the lower
# Over the steps of a gate run, candidate's error / SGLang's against the exact value: the
# median, the largest, and the share of steps above the declared slack, at most; and the
# largest of a single row. Each leaves room over what gate runs of the layer launch
# gave on random weights and on layers of the checkpoint: about four times for the
# largest step and for the share of steps above the slack, twice for a single row.
# A stage that loses 4 bits of every value is at 15; one that is a bf16 step
# off in every 256th element at 1.006 in every step, in every 2048th at 1.0008.
# ``balance``: the rows above the slack are at most this many times the rows as far
# below 1 (a stage as exact as SGLang is as often better as worse).
# The bounds are for the transition: a stage that sums in SGLang's order is held to
# SGLang's bytes instead.
STAT = {"median": 1.0001, "max": 1.005, "share": 0.03, "row": 1.05, "balance": 2.0}
NEGATIVES = {
    "order": "the last all-reduce adds the ranks' partials in the order 3, 2, 1, 0",
    "skew": "rank 3's output is one bf16 step off in one element",
    "rowdep": "a step of more than 8 rows moves one column of every row by one bf16 step",
    "coarse": "the routed experts' sum keeps 4 bits less of every value",
    "pick": "one of a row's four routed products is one f32 step off, where their rounded sum is the same bf16",
    "blocks": "(layer) the first two selected blocks of row 0 change places",
    "stalekv": "(layer, span) one K row of the step is not what the front wrote",
    "wrotekv": "(span) the step wrote one K row of the layer it attends over",
    "coarseattn": "(layer) the attention output keeps 4 bits less of every value",
    "finalnorm": "(last) one element of the model's normed output is one bf16 step off",
    "unmasked": "(entry) a token of another rank's shard gives a row of this rank's weight, not zeros",
    "skewemb": "(entry) rank 3's embeddings are one bf16 step off in one element",
    "eatnan": "the routed experts' sum has 0 where SGLang's has a NaN or an Inf",
    "logit": "one score of the router is one f32 step off (--logits bytes)",
    "expert": "row 0's fourth expert is the one whose score ranks fifth, on SGLang's own scores",
    "higher": "(--ties) row 0's first two experts, whose scores tie, change places: the tie goes to the higher expert",
    "drift": "every 2048th element of the routed experts' sum is one bf16 step off (a gate run's statistics)",
    "nanbits": "NOT a defect: the routed experts' sum holds torch's NaN (7fc0) where SGLang's holds a NaN; a special step passes it",
    "frozen": "(graph) a captured step reads copies of its inputs, not the step's tensors: a replay sees the captured values",
    "carried": "(graph) a captured step counts its replays, and every third is one bf16 step off in one element: state a launch hands to the next",
}
REJECTED_BY = {
    "order": "|out",
    "skew": "|out|ranks",
    "rowdep": "rows|",
    "coarse": "|routed@exact",
    "pick": "|y",
    "blocks": "|topk_idx",
    "stalekv": "|state:k",
    "wrotekv": "|state:k",
    "coarseattn": "|attn@exact",
    "finalnorm": "|hidden",
    "unmasked": "|res_new",
    "skewemb": "|res_new|ranks",
    "eatnan": "|routed@where",
    "logit": "|logits",
    "expert": "|ids@own_logits",
    "higher": "|ids@own_logits",
    "drift": "STAT",
    "nanbits": "(nothing: the bits of a NaN are not held on a special step)",
    "frozen": "graph|",
    "carried": "|step2|",
}


class Ring:
    """``--single``: four threads of this process in place of the four ranks. A thread
    runs alone (``run``) between the points where the ranks exchange tensors."""

    def __init__(self):
        self.meet, self.run, self.slots, self.local = (
            threading.Barrier(TP),
            threading.Lock(),
            [None] * TP,
            threading.local(),
        )

    def wait(self) -> None:
        self.run.release()
        try:
            self.meet.wait()
        finally:
            self.run.acquire()

    def exchange(self, value) -> list:
        """Every rank's ``value`` of this point, in rank order."""
        self.slots[self.local.rank] = value
        self.wait()
        every = list(self.slots)
        self.wait()
        return every


RING = None  # set by --single


def barrier() -> None:
    if RING is not None:
        RING.wait()
    else:
        import torch.distributed as dist

        dist.barrier()


# --------------------------------------------------------------------------- inputs


def request(seed, req: int, kind: str) -> SimpleNamespace:
    """One request's 8 rows, the same on every rank (CPU generator): every rank's
    attention output, the residual, every rank's shared-expert output."""
    g = torch.Generator().manual_seed(C._seed(seed, "four", req, kind))
    attn = torch.randn(TP, REQ, ATTN_K, generator=g)
    residual = torch.randn(REQ, S.HIDDEN, generator=g)
    shared = torch.randn(TP, REQ, S.HIDDEN, generator=g) * 0.5
    if kind == "wide":
        attn[0] = attn[0] * 2.0**17
        attn[2] = -attn[0]
        shared[0] = shared[0] * 2.0**18
        shared[2] = -shared[0]
    elif kind != "randn":
        raise ValueError(f"kind {kind!r}: {KINDS}")
    return SimpleNamespace(
        attn=attn.bfloat16(), residual=residual.bfloat16(), shared=shared.bfloat16()
    )


def step_inputs(
    seed, reqs, kind: str, rank: int, dev, computed: bool = False
) -> SimpleNamespace:
    """The tensors of a step of the requests ``reqs`` for rank ``rank``, on its card;
    ``computed``: no shared-expert output (the half layer computes it)."""
    parts = [request(seed, r, kind) for r in reqs]
    rows = REQ * len(reqs)
    return SimpleNamespace(
        attn=torch.cat([p.attn[rank] for p in parts]).contiguous().to(dev),
        residual=torch.cat([p.residual for p in parts]).contiguous().to(dev),
        shared=None
        if computed
        else torch.cat([p.shared[rank] for p in parts]).contiguous().to(dev),
        slots=torch.arange(rows, dtype=torch.int64, device=dev),
        rows=rows,
        reqs=list(reqs),
        step=None,
    )


def timed(runner, times: list) -> None:
    """Note in ``times`` the wall time (ms) of every eager step of ``runner``, from an
    idle card to an idle card: the kernels' time and what the step costs the host
    (a launch's call, a table's fill). No record: a number to read beside another
    tree's of the same run."""
    step = runner.step

    def stepped(i):
        if torch.cuda.is_current_stream_capturing():
            return step(i)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = step(i)
        torch.cuda.synchronize()
        times.append(round((time.perf_counter() - t0) * 1e3, 3))
        return out

    runner.step = stepped


def computes_shared(args) -> bool:
    """The half layer has no shared-expert input: it computes it, or it is dense."""
    return args.shared == "computed" or args.segment == "dense"


# a span's special cases: the last request's rows of q and of the residual (the same on
# every rank), and the newest committed key or value of that request in the layer's
# caches, which every row of it attends to
SPAN_SPECIAL_ROWS = ("q", "residual")
SPAN_SPECIAL_KEYS = ("k", "v")


def specials(args) -> list:
    if args.segment in ("span", "last"):
        names = [f"{t}:{w}" for t in SPAN_SPECIAL_ROWS for w in C.SPECIALS]
        names += [f"{t}:{w}" for t in SPAN_SPECIAL_KEYS for w in (*C.BITS, "big")]
        if args.specials:
            picked = args.specials.split(",")
            unknown = [n for n in picked if n not in names]
            if unknown:
                raise SystemExit(f"--specials {unknown}: {names}")
            return picked
        return names
    targets = [
        # one rank: the tensors of ranks 1 and 2 are rank 0's
        (t.partition("@")[0] + "@0") if (args.tp == 1 and "@" in t) else t
        for t in SPECIAL_TARGETS
        if not (t.startswith("shared") and computes_shared(args))
    ]
    names = [f"{t}:{w}" for t in targets for w in C.SPECIALS]
    if args.specials:
        picked = args.specials.split(",")
        unknown = [n for n in picked if n not in names]
        if unknown:
            raise SystemExit(f"--specials {unknown}: {names}")
        return picked
    return names


def spoil_step(i, name: str, rank: int, seed) -> None:
    """Put the special values ``name`` into the last request's rows of a step's
    inputs, in place: ``<tensor>@<rank>`` on that rank alone, ``<tensor>`` on every rank
    (the same values)."""
    target, _, what = name.partition(":")
    field, _, only = target.partition("@")
    if only and int(only) != rank:
        return
    if field in SPAN_SPECIAL_KEYS and getattr(i, "topk", None) is not None:
        # a span: the key (or value) in the layer's cache, in this run's copy and in
        # every fresh copy the judge takes
        st = i.step
        last = st.reqs - 1
        slot = int(
            st.req_to_token[int(st.req_pool_indices[last]), int(st.seq_lens[last]) - 1]
        )

        def spoiled(pools):
            G.Segment.spoil_key(pools[field], slot, what)
            return pools

        spoiled(i.pools)
        fresh = i.fresh
        i.fresh = lambda: spoiled(fresh())
        return
    C.spoil_rows(getattr(i, field), slice(i.rows - REQ, i.rows), what, seed)


def real_steps(directory: str, layer: int) -> dict:
    """The captured steps of a layer: {step: {rows: {rank: path}}}."""
    import glob
    import re

    found = {}
    for path in glob.glob(os.path.join(directory, f"verify_s*_w*_L{layer:02d}_r?.pt")):
        m = re.search(r"verify_s(\d+)_w(\d+)_L\d+_r(\d)\.pt$", path)
        if m:
            found.setdefault(int(m.group(1)), {}).setdefault(int(m.group(2)), {})[
                int(m.group(3))
            ] = path
    return found


def real_inputs(path: str, rank: int, dev, computed: bool) -> SimpleNamespace:
    """A captured step of a MoE layer as the half layer's inputs of this rank."""
    t = torch.load(path, map_location="cpu", weights_only=True)["t"]
    need = ["attn.out", "front.res_new"] + ([] if computed else ["ffn.shared"])
    missing = [n for n in need if not isinstance(t.get(n), torch.Tensor)]
    if missing:
        raise RuntimeError(f"{path} has no {missing}")
    rows = int(t["attn.out"].shape[0])
    return SimpleNamespace(
        attn=t["attn.out"].to(dev).contiguous(),
        residual=t["front.res_new"].to(dev).contiguous(),
        shared=None if computed else t["ffn.shared"].to(dev).contiguous(),
        slots=torch.arange(rows, dtype=torch.int64, device=dev),
        rows=rows,
        reqs=[],
        step=None,
    )


def real_layer_steps(directory: str, layer: int) -> dict:
    """The captured steps of a layer that hold the requests' context: {rows: step}."""
    import gfx942_real as R

    _, prefixes, _, _ = R.catalog(directory)
    return {
        rows: step
        for (step, rows, lay), ranks in sorted(prefixes.items(), reverse=True)
        if lay == layer and len(ranks) == TP
    }


def real_layer_inputs(
    directory: str, step: int, rows: int, layer: int, rank: int, dev
) -> SimpleNamespace:
    """A captured step of a layer as a whole layer's inputs of this rank: the layer's
    input and residual, the step's metadata, and the requests' captured context as
    caches of this run's own (gfx942_real.Verify.caches), the step's rows blanked:
    the front is to write them."""
    import io

    import gfx942_real as R

    layers, prefixes, steps, _ = R.catalog(directory)
    t = R.load(layers[step, rows, layer][rank])[1]
    pre = {r: R.load(path)[1] for r, path in prefixes[step, rows, layer].items()}
    meta, st_t = R.load(
        steps[step, rows][rank if rank in steps[step, rows] else min(steps[step, rows])]
    )
    led = J.Ledger("the capture", out=io.StringIO())
    made = R.Verify(led, dev).caches(
        f"real|s{step}|w{rows}|L{layer}|r{rank}", pre[rank], pre[min(pre)], st_t, meta
    )
    missing = [
        n
        for n in ("front.value", "front.residual")
        if not isinstance(t.get(n), torch.Tensor)
    ]
    if made is None or missing:
        raise RuntimeError(
            f"the capture's step {step} of {rows} rows, layer {layer}, rank {rank}: {missing or [r['detail'] for r in led.records]}"
        )
    table, pools, max_seqlen = made
    positions, row_req = st_t["positions"].to(dev), st_t["row_req"].to(dev)
    loc = (
        table[row_req, positions].to(torch.int64).contiguous()
    )  # the step's rows' slots in these caches
    for pool in pools.values():
        pool[loc] = float("nan")
    step_like = SimpleNamespace(
        rows=rows,
        reqs=int(st_t["seq_lens"].numel()),
        positions=positions.contiguous(),
        out_cache_loc=loc,
        seq_lens=st_t["seq_lens"].to(dev).contiguous(),
        req_pool_indices=st_t["req_pool_indices"].to(dev).contiguous(),
        row_seq_lens=st_t["row_seq_lens"].to(dev).contiguous(),
        row_req=row_req.contiguous(),
        req_to_token=table.contiguous(),
        max_kv_len=max_seqlen,
        page_size=1,
    )
    return SimpleNamespace(
        value=t["front.value"].to(dev).contiguous(),
        residual=t["front.residual"].to(dev).contiguous(),
        step=step_like,
        pools={n: v.clone() for n, v in pools.items()},
        fresh=lambda: {n: v.clone() for n, v in pools.items()},
        slots=torch.arange(rows, dtype=torch.int64, device=dev),
        rows=rows,
        reqs=[],
        attn=None,
        shared=None,
    )


def layer_inputs(world, reqs, dev) -> SimpleNamespace:
    """A whole layer's step of the requests ``reqs`` of ``world`` (the same on every
    rank): the tensors, the step's metadata and this run's own copy of the caches."""
    st = world.step(reqs)
    return SimpleNamespace(
        value=st.input("layer_x", S.HIDDEN, "randn", 0.5),
        residual=st.input("layer_res", S.HIDDEN, "randn", 4.0),
        step=st,
        pools=world.pools(),
        fresh=world.pools,
        slots=torch.arange(st.rows, dtype=torch.int64, device=dev),
        rows=st.rows,
        reqs=list(reqs),
        attn=None,
        shared=None,
    )


def span_inputs(world, after, reqs, dev) -> SimpleNamespace:
    """A span's step of the requests ``reqs`` (the same on every rank): the layer's q
    and SGLang's selection for it over ``world``'s caches (the step's rows in them),
    the residual, and this run's own copy of the next layer's caches (``after``: the
    same slots, other values, the step's rows blank)."""
    st = world.step(reqs)
    idx_q = st.input("span_idx_q", S.HEAD_DIM, "unit")
    topk = S.select(
        idx_q,
        world.idx_k,
        st.req_to_token,
        st.row_seq_lens,
        st.row_req,
        st.max_kv_len,
        st.page_size,
    ).contiguous()[0]

    def pools():
        nxt = after.pools()
        return {
            **world.pools(("k", "v")),  # read: a step leaves them as they are
            "k2": nxt["k"],
            "v2": nxt["v"],
            "idx_k2": nxt["idx_k"],
        }

    return SimpleNamespace(
        q=st.input("span_q", S.Q_SIZE, "unit"),
        topk=topk.contiguous(),
        residual=st.input("layer_res", S.HIDDEN, "randn", 4.0),
        step=st,
        pools=pools(),
        fresh=pools,
        slots=torch.arange(st.rows, dtype=torch.int64, device=dev),
        rows=st.rows,
        reqs=list(reqs),
        value=None,
        attn=None,
        shared=None,
    )


def tokens_of(seed, req: int, rows: int, vocab: int, per_rank: int) -> torch.Tensor:
    """int64 [rows]: a request's tokens, the same wherever it is run: random over the
    vocabulary, two of them at the bounds of the ranks' shards (``per_rank`` rows a
    rank) and of the vocabulary."""
    g = torch.Generator().manual_seed(C._seed(seed, "entry_ids", req))
    ids = torch.randint(0, vocab, (rows,), generator=g)
    bounds = sorted(
        {0, vocab - 1}
        | {b for r in range(1, 4) for b in (r * per_rank - 1, r * per_rank)}
    )
    bounds = [b for b in bounds if 0 <= b < vocab]
    ids[1] = bounds[(2 * req) % len(bounds)]
    ids[rows - 3] = bounds[(2 * req + 1) % len(bounds)]
    return ids


def entry_inputs(world, reqs, dev, w) -> SimpleNamespace:
    """The entry's step of the requests ``reqs`` (the same on every rank): their
    tokens, the step's metadata and this run's own copy of layer 0's caches (the
    step's rows blank: the front writes them)."""
    st = world.step(reqs)
    ids = torch.cat(
        [tokens_of(world.seed, r, world.rpr, w.vocab, w.per_rank) for r in reqs]
    )
    return SimpleNamespace(
        input_ids=ids.to(dev).contiguous(),
        step=st,
        pools=world.pools(),
        fresh=world.pools,
        slots=torch.arange(st.rows, dtype=torch.int64, device=dev),
        rows=st.rows,
        reqs=list(reqs),
        value=None,
        residual=None,
        attn=None,
        shared=None,
        head="entry",
    )


def last_inputs(world, reqs, dev) -> SimpleNamespace:
    """The last layer's step of the requests ``reqs`` (the same on every rank): a
    span's q, selection and residual over ``world``'s caches (the step's rows in
    them), with no layer after it (``tail``: the model's norm follows)."""
    st = world.step(reqs)
    idx_q = st.input("span_idx_q", S.HEAD_DIM, "unit")
    topk = S.select(
        idx_q,
        world.idx_k,
        st.req_to_token,
        st.row_seq_lens,
        st.row_req,
        st.max_kv_len,
        st.page_size,
    ).contiguous()[0]

    def pools():
        return world.pools(("k", "v"))  # read: a step leaves them as they are

    return SimpleNamespace(
        q=st.input("span_q", S.Q_SIZE, "unit"),
        topk=topk.contiguous(),
        residual=st.input("layer_res", S.HIDDEN, "randn", 4.0),
        step=st,
        pools=pools(),
        fresh=pools,
        slots=torch.arange(st.rows, dtype=torch.int64, device=dev),
        rows=st.rows,
        reqs=list(reqs),
        value=None,
        attn=None,
        shared=None,
        tail="final",
    )


class Later(C.World):
    """A world some steps on: the same table, slots and caches (its tensors, not
    copies), every request's committed prefix ``grown[r]`` rows longer, a step of 8
    rows a request at the first positions past it, and values of this step's own
    (``salt``) in a step's inputs and in the rows a front stage would have written.
    The world holds the positions for it (``rows_per_req`` 8 + ``ROOM``)."""

    def __init__(self, world, grown, salt):
        self.__dict__.update(vars(world))
        self.prefixes = [p + g for p, g in zip(world.prefixes, grown)]
        self.rpr = REQ
        self.seed = C._seed(world.seed, "later", salt)
        self.fill = C._seed(world.fill, "later", salt)

    def step_slots(self, req: int) -> torch.Tensor:
        return super().step_slots(req)[: self.rpr]


def context_inputs(args, ctx, world, after, reqs) -> SimpleNamespace:
    """A step of the requests ``reqs`` of ``world`` for a segment that has a context
    (``after``: a span's next layer)."""
    if args.segment == "span":
        return span_inputs(world, after, reqs, ctx.device)
    if args.segment == "last":
        return last_inputs(world, reqs, ctx.device)
    if args.segment == "entry":
        return entry_inputs(world, reqs, ctx.device, ctx.weights)
    return layer_inputs(world, reqs, ctx.device)


def scenarios(args, ctx):
    """(name, kind, requests -> this rank's inputs of a step of them, which of the
    run's input seeds)."""
    if args.segment == "ffn" and args.inputs.startswith("real:"):
        steps = real_steps(args.inputs[5:], int(args.layer))
        order = sorted(steps)
        for k, step in enumerate(order):
            other = order[(k + 1) % len(order)]

            def make(reqs, step=step, other=other):
                which = (
                    other if reqs and reqs[0] >= 4 else step
                )  # the requests a graph is replayed on: the next step
                return real_inputs(
                    steps[which][REQ * len(reqs)][ctx.rank],
                    ctx.rank,
                    ctx.device,
                    args.shared == "computed",
                )

            yield f"real.s{step}", "randn", make, k
    elif args.inputs.startswith(
        "real:"
    ):  # a whole layer on the capture's steps that hold the requests' context
        by_rows = real_layer_steps(args.inputs[5:], int(args.layer))
        yield (
            "real",
            "randn",
            (
                lambda reqs: real_layer_inputs(
                    args.inputs[5:],
                    by_rows[REQ * len(reqs)],
                    REQ * len(reqs),
                    int(args.layer),
                    ctx.rank,
                    ctx.device,
                )
            ),
            0,
        )
    elif args.segment in ("ffn", "dense"):
        for k in range(args.seeds):
            seed = args.seed + k
            for kind in args.kinds.split(","):
                name = kind if k == 0 else f"{kind}.s{seed}"
                yield (
                    name,
                    kind,
                    (
                        lambda reqs, kind=kind, seed=seed: step_inputs(
                            seed,
                            reqs,
                            kind,
                            ctx.rank,
                            ctx.device,
                            computes_shared(args),
                        )
                    ),
                    k,
                )
    elif args.segment == "span":
        for context in args.contexts.split(","):
            world = C.World(K.prefixes_of(context), ctx.device, seed=args.seed)
            world.fill_step_rows()  # the layer's caches hold the step's rows
            after = C.World(
                K.prefixes_of(context),
                ctx.device,
                seed=args.seed,
                fill_seed=args.seed + 1,
            )
            yield (
                context,
                "randn",
                (
                    lambda reqs, world=world, after=after: span_inputs(
                        world, after, reqs, ctx.device
                    )
                ),
                0,
            )
    elif args.segment == "entry":
        for context in args.contexts.split(","):
            world = C.World(K.prefixes_of(context), ctx.device, seed=args.seed)
            yield (
                context,
                "randn",
                (
                    lambda reqs, world=world: entry_inputs(
                        world, reqs, ctx.device, ctx.weights
                    )
                ),
                0,
            )
    elif args.segment == "last":
        for context in args.contexts.split(","):
            world = C.World(K.prefixes_of(context), ctx.device, seed=args.seed)
            world.fill_step_rows()  # the layer's caches hold the step's rows
            yield (
                context,
                "randn",
                (lambda reqs, world=world: last_inputs(world, reqs, ctx.device)),
                0,
            )
    else:
        for context in args.contexts.split(","):
            world = C.World(K.prefixes_of(context), ctx.device, seed=args.seed)
            yield (
                context,
                "randn",
                (lambda reqs, world=world: layer_inputs(world, reqs, ctx.device)),
                0,
            )


def opposite_down(seed: int, rank: int, dev) -> SimpleNamespace:
    """The random dense_down of rank ``rank``. Ranks 0 and 2: one set of raw MXFP8
    parameters with its scales 2**17 above the others', rank 2's with the sign of
    every weight that is not zero flipped; on one gate_up their MLP outputs are each
    other's negatives, bit for bit. Ranks 1 and 3: their own."""
    name = "dense_down"
    if rank not in (0, 2):
        return S.random_fp8_linear(name, seed + rank, dev)
    n, k = sum(S.FP8_LINEARS[name][0]), S.FP8_LINEARS[name][1]
    gen = torch.Generator(device=dev).manual_seed(seed)
    w, s = S.random_mxfp8(n, k, gen)
    if rank == 2:
        w = torch.where((w & 0x7F) != 0, w ^ 0x80, w)
    lin = S.build_fp8_linear(name, (w, s + 17))
    lin.raw, lin.twins = (w, s + 17), None
    return lin


def shard_of(vocab: int, rank: int, tp: int) -> tuple:
    """SGLang's shard of a vocabulary of ``vocab`` tokens on rank ``rank`` of ``tp``
    (``VocabParallelEmbedding.shard_indices``, as its constructor makes them without
    an added vocabulary) and the rows of a rank's weight."""
    from sglang.srt.layers.vocab_parallel_embedding import (
        DEFAULT_VOCAB_PADDING_SIZE,
        VocabParallelEmbedding,
        pad_vocab_size,
    )

    padding = DEFAULT_VOCAB_PADDING_SIZE
    if pad_vocab_size(vocab, padding) % tp != 0:
        padding *= tp
    padded = pad_vocab_size(vocab, padding)
    shard = VocabParallelEmbedding._get_indices(padded, padded, vocab, vocab, rank, tp)
    return shard, padded // tp


def entry_weights(args, rank: int, dev) -> SimpleNamespace:
    """This rank's weights of the entry: its rows of the token embeddings as SGLang's
    loader leaves them (the shard's rows, then zeros to the rows of a rank), their
    shard, and layer 0's front."""
    real = args.weights == "real"
    vocab = S.VOCAB if real else SMALL_VOCAB
    shard, per_rank = shard_of(vocab, rank, TP)
    first, end = shard.org_vocab_start_index, shard.org_vocab_end_index
    embed = torch.zeros(per_rank, S.HIDDEN, dtype=torch.bfloat16, device=dev)
    if real:
        embed[: end - first] = S.real_model_weight(
            "embed_tokens.weight", dev, (first, end)
        )
    else:
        # one table for the four ranks, a rank its rows; a few zeros of both signs
        g = torch.Generator().manual_seed(C._seed(args.seed, "four_embed"))
        table = (torch.randn(vocab, S.HIDDEN, generator=g) * 0.05).bfloat16()
        table[::7, 5] = 0.0
        table.view(torch.int16)[3::11, 9] = -32768  # -0.0
        embed[: end - first] = table[first:end].to(dev)
    w = SimpleNamespace(
        embed=embed, shard=shard, vocab=vocab, per_rank=per_rank, entry=True
    )
    if real:
        w.norm_in = S.real_norm_weight("input_layernorm", 0, dev)
        w.qkv = S.real_fp8_linear("qkv_idx", 0, rank, dev)
        w.qk_norms = S.real_qk_norms(0, dev)
    else:
        w.norm_in = C.small_weight(args.seed, "four_norm_in", S.HIDDEN, dev)
        w.qkv = S.random_fp8_linear("qkv_idx", args.seed + 20 + rank, dev)
        w.qk_norms = SimpleNamespace(
            **{
                n: C.small_weight(args.seed, f"four_{n}", S.HEAD_DIM, dev)
                for n in ("q", "k", "idx_q", "idx_k")
            }
        )
    w.rope = S.rope_table(args.max_position, dev)[1]
    return w


def embed_rows(weight, shard, ids) -> torch.Tensor:
    """SGLang's rows of a rank's vocabulary shard for the tokens ``ids``
    (``VocabParallelEmbedding._embed_local_shard``): under TP its fused kernel, zeros
    for a token of another rank's shard; on one rank the plain lookup."""
    if TP == 1:
        return torch.nn.functional.embedding(ids.long(), weight)
    from sglang.kernels.ops.embeddings.vocab_parallel_embedding import (
        vocab_parallel_embedding,
    )

    return vocab_parallel_embedding(
        ids.contiguous(),
        weight,
        shard.org_vocab_start_index,
        shard.org_vocab_end_index,
        shard.num_org_vocab_padding,
        shard.added_vocab_start_index,
        shard.added_vocab_end_index,
    )


def dense_weights(args, rank: int, dev) -> SimpleNamespace:
    """This rank's weights of a dense half layer (``--segment dense``)."""
    if args.weights == "real":
        if not S.parse_layer(args.layer)[1] and S.parse_layer(args.layer)[2] >= 3:
            raise SystemExit(
                f"--segment dense --layer {args.layer}: the target's layers 0 to 2 and the draft's (d0 ..) are dense"
            )
        oproj = S.real_fp8_linear("o_proj", args.layer, rank, dev)
        norm_w = S.real_norm_weight("post_attention_layernorm", args.layer, dev)
        dgu = S.real_fp8_linear("dense_gate_up", args.layer, rank, dev)
        ddn = S.real_fp8_linear("dense_down", args.layer, rank, dev)
    else:
        twin = 0 if rank == 2 else rank
        oproj = S.random_fp8_linear("o_proj", args.seed + 10 + twin, dev)
        norm_w = C.small_weight(args.seed, "four_norm", S.HIDDEN, dev)
        dgu = S.random_fp8_linear("dense_gate_up", args.seed + 50 + twin, dev)
        ddn = opposite_down(args.seed + 60, rank, dev)
    return SimpleNamespace(oproj=oproj, norm_w=norm_w, dgu=dgu, ddn=ddn, dense=True)


def rank_weights(args, rank: int, dev) -> SimpleNamespace:
    """This rank's weights as SGLang holds them. Random: ranks 0 and 2 share one o_proj
    (the ``wide`` inputs cancel through it); everything else a rank's own."""
    if args.segment == "dense":
        return dense_weights(args, rank, dev)
    if args.segment == "entry":
        return entry_weights(args, rank, dev)
    dense = args.segment == "span" and args.dense  # a span of a dense layer
    tailed = args.segment == "last"  # the last layer: the model's norm follows
    if dense:
        w = dense_weights(args, rank, dev)
    else:
        if args.weights == "real":
            oproj = S.real_fp8_linear("o_proj", args.layer, rank, dev)
            norm_w = S.real_norm_weight("post_attention_layernorm", args.layer, dev)
            gate, bias = S.real_router(args.layer, dev)
            raw = S.real_experts_raw(args.layer, rank, dev)
        else:
            oproj = S.random_fp8_linear(
                "o_proj", args.seed + 10 + (0 if rank == 2 else rank), dev
            )
            norm_w = C.small_weight(args.seed, "four_norm", S.HIDDEN, dev)
            g = torch.Generator().manual_seed(C._seed(args.seed, "four_router"))
            gate = (
                (torch.randn(S.EXPERTS, S.HIDDEN, generator=g) * 0.02)
                .bfloat16()
                .to(dev)
            )
            bias = (torch.randn(S.EXPERTS, generator=g) * 0.01).to(dev)
            if args.pool:
                # the same pool on every rank: a sigmoid is below 1, so with 4 on
                # their correction bias every row's top 4 are experts of the pool
                gp = torch.Generator().manual_seed(
                    C._seed(args.seed, "four_pool", args.pool)
                )
                members = torch.randperm(S.EXPERTS, generator=gp)[: args.pool]
                bias[members.to(dev)] += POOL_BIAS
            if args.ties:
                # the same on every rank: a group's experts hold its first one's
                # router row and the group's bias
                for experts, lift in TIES:
                    gate[list(experts)] = gate[experts[0]].clone()
                    bias[list(experts)] = lift
            raw = S.random_experts_raw(args.seed + 100 + rank, dev)
        w = SimpleNamespace(
            oproj=oproj,
            norm_w=norm_w,
            gate=gate,
            bias=bias,
            raw=raw,
            method=S.build_experts(raw),
        )
    real = args.weights == "real"
    layered = args.segment in ("layer", "span")
    # a span's front is the next layer's
    front = int(args.layer) + 1 if (real and args.segment == "span") else args.layer
    if not dense and (layered or tailed or args.shared == "computed"):
        if real:
            w.sgu = S.real_fp8_linear("shared_gate_up", args.layer, rank, dev)
            w.sdn = S.real_fp8_linear("shared_down", args.layer, rank, dev)
        else:
            w.sgu = S.random_fp8_linear("shared_gate_up", args.seed + 30 + rank, dev)
            w.sdn = S.random_fp8_linear("shared_down", args.seed + 40 + rank, dev)
    if layered:
        if real:
            w.norm_in = S.real_norm_weight("input_layernorm", front, dev)
            w.qkv = S.real_fp8_linear("qkv_idx", front, rank, dev)
            w.qk_norms = S.real_qk_norms(front, dev)
        else:
            w.norm_in = C.small_weight(args.seed, "four_norm_in", S.HIDDEN, dev)
            w.qkv = S.random_fp8_linear("qkv_idx", args.seed + 20 + rank, dev)
            w.qk_norms = SimpleNamespace(
                **{
                    n: C.small_weight(args.seed, f"four_{n}", S.HEAD_DIM, dev)
                    for n in ("q", "k", "idx_q", "idx_k")
                }
            )
        w.rope = S.rope_table(args.max_position, dev)[1]
    if tailed:
        w.norm_final = (
            S.real_model_weight("norm.weight", dev)
            if real
            else C.small_weight(args.seed, "four_norm_final", S.HIDDEN, dev)
        )
    return w


# --------------------------------------------------------------------------- SGLang's


class Stock:
    """The half layer of one rank as SGLang runs it; the all-reduces are AITER's."""

    def __init__(self, rank: int, dev, group, weights):
        self.rank, self.dev, self.w = rank, dev, weights
        self.ca = None
        if RING is None:
            from aiter.dist.device_communicators.custom_all_reduce import (
                CustomAllreduce,
            )

            self.ca = CustomAllreduce(group, dev)
            assert not self.ca.disabled, "AITER's custom all-reduce is disabled here"
        self.norm = S.gemma_norm(weights.norm_w) if hasattr(weights, "norm_w") else None
        self.norm_in = (
            S.gemma_norm(weights.norm_in) if hasattr(weights, "norm_in") else None
        )
        self.norm_final = (
            S.gemma_norm(weights.norm_final) if hasattr(weights, "norm_final") else None
        )

    def reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.ca is None:  # --single: what AITER's all-reduce was measured to be
            return rank_sum(RING.exchange(x.contiguous()))
        out = self.ca.custom_all_reduce(x.contiguous())
        assert out is not None, "custom_all_reduce declined the input"
        return out.clone()

    def ffn(self, attn, residual, shared=None) -> dict:
        """The FFN half from this rank's attention output; ``shared``: the shared
        expert's output where it is an input, else the rank's MLP on the normed rows."""
        w = self.w
        summed = self.reduce(S.fp8_linear(w.oproj, attn))
        xn, res_out = S.add_norm(self.norm, summed.clone(), residual.clone())
        logits = S.router_logits(xn, w.gate)
        ids, weights = S.gate(logits, w.bias)
        routed, y = S.experts_picks(w.method, xn, ids, weights)
        if shared is None:
            shared = S.mlp(w.sgu, w.sdn, xn)
        partial = routed + shared
        return {
            "res_out": res_out,
            "xn": xn,
            "logits": logits,
            "ids": ids,
            "weights": weights,
            "y": y,
            "routed": routed,
            "shared": shared,
            "partial": partial,
            "out": self.reduce(partial),
        }

    def dense(self, attn, residual) -> dict:
        """The FFN half of a dense layer from this rank's attention output."""
        w = self.w
        summed = self.reduce(S.fp8_linear(w.oproj, attn))
        xn, res_out = S.add_norm(self.norm, summed.clone(), residual.clone())
        partial = S.mlp(w.dgu, w.ddn, xn)
        return {
            "res_out": res_out,
            "xn": xn,
            "partial": partial,
            "out": self.reduce(partial),
        }

    def front_attn(self, i) -> dict:
        """The attention half but its o_proj, on ``i.pools``: the front writes the
        step's rows into them, the selection and the attention read them."""
        w, st, p = self.w, i.step, i.pools
        xn, res_new = S.add_norm(self.norm_in, i.value.clone(), i.residual.clone())
        q, idx_q = S.front(
            S.fp8_linear(w.qkv, xn),
            st.positions,
            st.out_cache_loc,
            w.qk_norms,
            w.rope,
            p["k"],
            p["v"],
            p["idx_k"],
            st.page_size,
        )
        topk = S.select(
            idx_q,
            p["idx_k"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            st.max_kv_len,
            st.page_size,
        ).contiguous()
        attn = S.sparse_attn(
            q,
            p["k"],
            p["v"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            topk,
            st.page_size,
        )
        return {
            "res_new": res_new,
            "q": q,
            "idx_q": idx_q,
            "topk_idx": topk[0],
            "attn": attn,
        }

    def span_core(self, i) -> torch.Tensor:
        """A span's attention: the layer's q over its selected blocks."""
        st, p = i.step, i.pools
        return S.sparse_attn(
            i.q,
            p["k"],
            p["v"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            i.topk[None].contiguous(),
            st.page_size,
        )

    def span_front(self, i, out, res_out, pools) -> dict:
        """The next layer's front and selection from a layer's output and residual,
        into ``pools`` (``k2``, ``v2``, ``idx_k2``)."""
        w, st = self.w, i.step
        xn, res_new = S.add_norm(self.norm_in, out.clone(), res_out.clone())
        q, idx_q = S.front(
            S.fp8_linear(w.qkv, xn),
            st.positions,
            st.out_cache_loc,
            w.qk_norms,
            w.rope,
            pools["k2"],
            pools["v2"],
            pools["idx_k2"],
            st.page_size,
        )
        topk = S.select(
            idx_q,
            pools["idx_k2"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            st.max_kv_len,
            st.page_size,
        ).contiguous()
        return {"res_new": res_new, "q": q, "idx_q": idx_q, "topk_idx": topk[0]}

    def half(self, attn, residual) -> dict:
        """The FFN half of a span's layer: the dense one or the MoE one, its shared
        expert computed."""
        if getattr(self.w, "dense", False):
            return self.dense(attn, residual)
        return self.ffn(attn, residual)

    def span(self, i, attn=None) -> dict:
        attn = self.span_core(i) if attn is None else attn
        half = self.half(attn, i.residual)
        return {
            "attn": attn,
            **half,
            **self.span_front(i, half["out"], half["res_out"], i.pools),
        }

    def embed(self, i) -> torch.Tensor:
        """The step's embeddings: this rank's rows of its shard, summed over the
        ranks (on one rank SGLang sums nothing)."""
        part = embed_rows(self.w.embed, self.w.shard, i.input_ids)
        return self.reduce(part) if TP > 1 else part

    def entry_front(self, i, emb, pools) -> dict:
        """Layer 0's front and selection from the step's embeddings (its input norm
        has no residual to add), into ``pools``."""
        w, st = self.w, i.step
        xn = S.norm_only(self.norm_in, emb.clone())
        q, idx_q = S.front(
            S.fp8_linear(w.qkv, xn),
            st.positions,
            st.out_cache_loc,
            w.qk_norms,
            w.rope,
            pools["k"],
            pools["v"],
            pools["idx_k"],
            st.page_size,
        )
        topk = S.select(
            idx_q,
            pools["idx_k"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            st.max_kv_len,
            st.page_size,
        ).contiguous()
        return {"q": q, "idx_q": idx_q, "topk_idx": topk[0]}

    def entry(self, i) -> dict:
        emb = self.embed(i)
        return {"res_new": emb, **self.entry_front(i, emb, i.pools)}

    def final(self, out, res_out) -> dict:
        """The model's norm on a last layer's output and residual: the normed rows
        and the residual after the add (``final_norm_pair``: the norm on the pair)."""
        hidden, res_new = S.add_norm(self.norm_final, out.clone(), res_out.clone())
        return {"hidden": hidden, "res_new": res_new}

    def last(self, i, attn=None) -> dict:
        attn = self.span_core(i) if attn is None else attn
        half = self.half(attn, i.residual)
        return {"attn": attn, **half, **self.final(half["out"], half["res_out"])}

    def step(self, i) -> dict:
        if getattr(i, "head", None) == "entry":
            return self.entry(i)
        if getattr(i, "tail", None) == "final":
            return self.last(i)
        if getattr(i, "topk", None) is not None:
            return self.span(i)
        if getattr(self.w, "dense", False):
            return self.dense(i.attn, i.residual)
        if i.step is None:
            return self.ffn(i.attn, i.residual, i.shared)
        head = self.front_attn(i)
        return {**head, **self.ffn(head["attn"], head["res_new"])}

    def errors(self) -> dict:
        return {}

    def capture(self):
        # one card, the ranks in this process: there is no all-reduce to prepare
        return self.ca.capture() if self.ca is not None else contextlib.nullcontext()

    def close(self) -> None:
        if self.ca is not None:
            self.ca.close()


def gather(t: torch.Tensor) -> list:
    """The four ranks' tensors of this one's place (bf16 or int32), on the CPU."""
    if RING is not None:
        return RING.exchange(t.contiguous().cpu())
    import torch.distributed as dist

    src = t.contiguous()
    bits = (
        (src.view(torch.int16) if src.dtype == torch.bfloat16 else src)
        .cpu()
        .to(torch.int32)
    )  # gloo gathers no int16
    every = [torch.empty_like(bits) for _ in range(TP)]
    dist.all_gather(every, bits)
    if src.dtype == torch.bfloat16:
        return [e.to(torch.int16).view(torch.bfloat16) for e in every]
    return every


def rank_sum(parts, order=None) -> torch.Tensor:
    """bf16 of the partials added in f32 in ``order`` (rank order by default): SGLang's
    all-reduce of bf16 rows."""
    order = list(range(len(parts)) if order is None else order)
    acc = parts[order[0]].float()
    for r in order[1:]:
        acc = acc + parts[r].float()
    return acc.bfloat16()


def bump(t: torch.Tensor, rows, col: int) -> torch.Tensor:
    """``t`` with column ``col`` of ``rows`` moved by one bf16 step."""
    out = t.clone()
    bits = out.view(torch.int16)
    bits[rows, col] = bits[rows, col] ^ 1
    return out


class Negative:
    """SGLang's half layer with one defect (``NEGATIVES``): what the check must catch."""

    def __init__(self, name: str, ctx):
        if name not in NEGATIVES:
            raise SystemExit(f"neg:{name}: {sorted(NEGATIVES)}")
        self.name, self.ctx, self.stock = name, ctx, ctx.stock
        self.dense = getattr(ctx.weights, "dense", False)
        # frozen: the inputs of the last eager step (every step's copies stay alive, a
        # graph holds their addresses); carried: how often a graph was replayed
        self.last, self.pinned = {}, []
        self.count = torch.zeros((), dtype=torch.int64, device=ctx.device)
        allowed = (
            DENSE_NEGATIVES
            + (SPAN_NEGATIVES if ctx.args.segment == "span" else ())
            + GRAPH_NEGATIVES
        )
        entry_only = ("unmasked", "skewemb")
        if ctx.args.segment == "entry":
            if name not in ENTRY_NEGATIVES + GRAPH_NEGATIVES:
                raise SystemExit(f"neg:{name} on the entry: {ENTRY_NEGATIVES}")
        elif name in entry_only:
            raise SystemExit(f"neg:{name} is --segment entry's")
        if ctx.args.segment == "last" and name in SPAN_NEGATIVES + ("finalnorm",):
            if name not in LAST_NEGATIVES:
                raise SystemExit(f"neg:{name} on the last layer: {LAST_NEGATIVES}")
        elif name == "finalnorm":
            raise SystemExit("neg:finalnorm is --segment last's")
        if self.dense and name not in allowed:
            raise SystemExit(f"neg:{name} on a dense layer: {allowed}")
        if name == "wrotekv" and ctx.args.segment != "span":
            raise SystemExit("neg:wrotekv is --segment span's")
        if name == "higher" and not ctx.args.ties:
            raise SystemExit("neg:higher goes with --ties")

    def dense_step(self, i) -> dict:
        """The dense forms of ``coarse`` (the MLP output keeps 4 bits less) and
        ``eatnan`` (the residual sum has 0 where SGLang's has a NaN or an Inf)."""
        o = dict(self.stock.step(i))
        if self.name == "coarse":
            bits = o["partial"].clone().view(torch.int16)
            o["partial"] = (bits & ~15).view(torch.bfloat16)
            o["out"] = self.stock.reduce(o["partial"])
        else:
            r = o["res_out"]
            o["res_out"] = torch.where(
                torch.isfinite(r.float()), r, torch.zeros_like(r)
            )
        return o

    def step(self, i) -> dict:
        capturing = torch.cuda.is_current_stream_capturing()
        if self.name == "frozen":
            if capturing:  # the graph reads the copies the eager step before it left
                i = SimpleNamespace(**{**vars(i), **self.last})
            else:
                self.last = {
                    f: getattr(i, f).clone()
                    for f in STEP_FIELDS
                    if isinstance(getattr(i, f, None), torch.Tensor)
                }
                self.pinned.append(self.last)
            return dict(self.stock.step(i))
        if self.name == "carried":
            o = dict(self.stock.step(i))
            if capturing:  # in the graph alone: an eager step is SGLang's
                name = "out" if "out" in o else "res_new"
                self.count += 1
                o[name] = torch.where(self.count % 3 == 0, bump(o[name], 0, 7), o[name])
            return o
        if self.dense and self.name in ("coarse", "eatnan"):
            return self.dense_step(i)
        if self.name == "unmasked":
            # a rank's lookup without the mask: a token of another shard reads the
            # row of its index modulo the rank's rows
            w = self.ctx.weights
            part = torch.nn.functional.embedding(i.input_ids % w.per_rank, w.embed)
            emb = self.stock.reduce(part) if TP > 1 else part
            return {"res_new": emb, **self.stock.entry_front(i, emb, i.pools)}
        if self.name == "coarseattn" and getattr(i, "topk", None) is not None:
            attn = self.stock.span_core(i)
            attn = (attn.clone().view(torch.int16) & ~15).view(torch.bfloat16)
            if getattr(i, "tail", None) == "final":
                return self.stock.last(i, attn)
            return self.stock.span(i, attn)
        if self.name == "coarseattn":
            head = self.stock.front_attn(i)
            head["attn"] = (head["attn"].clone().view(torch.int16) & ~15).view(
                torch.bfloat16
            )
            return {**head, **self.stock.ffn(head["attn"], head["res_new"])}
        o = dict(self.stock.step(i))
        if self.name == "finalnorm":
            o["hidden"] = bump(o["hidden"], 0, 7)
        elif self.name == "skewemb":
            if self.ctx.rank == 3:
                o["res_new"] = bump(o["res_new"], 0, 7)
        elif self.name == "blocks":
            flat = o["topk_idx"].clone().view(-1)
            flat[0], flat[1] = flat[1].clone(), flat[0].clone()
            o["topk_idx"] = flat.view(o["topk_idx"].shape)
        elif self.name == "stalekv":
            # the cache the step's front wrote: a span's is the next layer's
            written = "k2" if "k2" in i.pools else "k"
            # (an index tensor and a fill on the card: a captured step takes both)
            i.pools[written].index_fill_(0, i.step.out_cache_loc[:1], 0)
        elif self.name == "wrotekv":
            i.pools["k"][i.step.out_cache_loc[0]] = i.pools["k2"][
                i.step.out_cache_loc[0]
            ]
        elif self.name == "order":
            parts = gather(o["partial"])
            o["out"] = rank_sum(parts, (3, 2, 1, 0)).to(self.ctx.device)
        elif self.name == "skew":
            if self.ctx.rank == 3:
                o["out"] = bump(o["out"], 0, 7)
        elif self.name == "rowdep":
            if i.rows > REQ:
                o["out"] = bump(o["out"], slice(None), 5)
        elif self.name == "coarse":
            bits = o["routed"].clone().view(torch.int16)
            o["routed"] = (bits & ~15).view(torch.bfloat16)
            o["partial"] = o["routed"] + o["shared"]
            o["out"] = self.stock.reduce(o["partial"])
        elif self.name == "pick":
            # row 0's first product one f32 step off in one element, one where the
            # row's four, added and rounded once, are the same bf16 as before: the
            # sum, and so the layer's output, stay SGLang's bytes
            y = o["y"].clone()
            moved = y[0, 0].clone()
            moved.view(torch.int32).add_(1)

            def rounded(first):
                total = first
                for k in range(1, y.shape[1]):
                    total = total + y[0, k]
                return total.bfloat16().view(torch.int16)

            keeps = (rounded(moved) == rounded(y[0, 0])).nonzero().flatten()
            assert keeps.numel(), "neg:pick: every element of row 0 moves its sum"
            y[0, 0, keeps[0]] = moved[keeps[0]]
            o["y"] = y
        elif self.name == "drift":
            bits = o["routed"].clone().view(torch.int16)
            bits.view(-1)[::2048] ^= 1
            o["routed"] = bits.view(torch.bfloat16)
            o["partial"] = o["routed"] + o["shared"]
            o["out"] = self.stock.reduce(o["partial"])
        elif self.name == "logit":
            lg = o["logits"].clone()
            lg.view(torch.int32).view(-1)[0] += 1
            o["logits"] = lg
            o["ids"], o["weights"] = S.gate(
                lg, self.ctx.weights.bias
            )  # its own gate on its own scores
        elif self.name == "expert":
            # row 0's fourth pick is the expert whose score ranks fifth; the scores,
            # the weights and the other picks stay SGLang's
            ranked = (o["logits"][:1].sigmoid() + self.ctx.weights.bias).topk(
                S.TOPK_EXPERTS + 1, dim=-1
            )
            fifth = ranked.indices[0, S.TOPK_EXPERTS]
            ids = o["ids"].clone()
            assert not (ids[0] == fifth).any(), "neg:expert: the fifth is a pick"
            ids[0, S.TOPK_EXPERTS - 1] = fifth
            o["ids"] = ids
        elif self.name == "higher":
            # row 0's first two picks, whose scores tie, the other way round; the
            # scores and the weights stay SGLang's (the pair's two weights are one
            # value)
            ids = o["ids"].clone()
            ids[0, :2] = o["ids"][0, :2].flip(0)
            o["ids"] = ids
        elif self.name == "nanbits":
            r = o["routed"]
            o["routed"] = torch.where(
                torch.isnan(r.float()), torch.full_like(r, float("nan")), r
            )
        elif self.name == "eatnan":
            r = o["routed"]
            o["routed"] = torch.where(torch.isfinite(r.float()), r, torch.zeros_like(r))
            o["partial"] = o["routed"] + o["shared"]
            o["out"] = self.stock.reduce(o["partial"])
        return o

    def errors(self) -> dict:
        return {}

    def capture(self):
        return self.stock.capture()

    def close(self) -> None:
        pass


def load_candidate(spec: str, ctx):
    import importlib
    import importlib.util

    if spec == "ref":
        return ctx.stock
    if spec.startswith("neg:"):
        return Negative(spec[4:], ctx)
    target, _, name = spec.rpartition(":")
    if not target:
        raise SystemExit(
            f"--candidate {spec!r}: ref, neg:<name> or <module or file.py>:<callable>"
        )
    if target.endswith(".py"):
        loaded = importlib.util.spec_from_file_location("gfx942_candidate", target)
        module = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    return getattr(module, name)(ctx)


# --------------------------------------------------------------------------- the judge


class _Exact(G.Segment):
    """The three statements of a stage that changes the structure of its sums, on the
    routed experts of a row (``Segment.compare_exact``)."""

    name = "four"
    exact_group = S.HIDDEN

    def exact(self, case):
        return case


def tensor(got: dict, name: str, like: torch.Tensor):
    """The candidate's ``name`` when it has SGLang's form, else None."""
    t = got.get(name)
    if isinstance(t, torch.Tensor) and t.shape == like.shape and t.dtype == like.dtype:
        return t
    return None


COMPARED = (
    "res_out",
    "xn",
    "logits",
    "ids@own_logits",
    "weights@own_logits",
    "routed@exact",
    "routed",
    "out",
    "res_out|ranks",
    "out|ranks",
)
SPECIAL_COMPARED = (
    "res_out",
    "xn",
    "logits@where",
    "logits",
    "ids@own_logits",
    "weights@own_logits",
    "routed@where",
    "routed",
    "out",
    "res_out|ranks",
    "out|ranks",
)


def tied(led, key: str, w, x, rows: int) -> None:
    """``--ties``: SGLang's own router on the candidate's normed rows scores each
    group's experts alike and gives every tie to the lower expert (a record)."""
    led.expect(f"{key}|ties", rows)
    scores = S.router_logits(x, w.gate)
    alike = torch.ones(rows, dtype=torch.bool, device=scores.device)
    for experts, _ in TIES:
        group = scores[:, list(experts)].view(torch.int32)
        alike &= (group == group[:, :1]).all(1)
    picks = torch.tensor(TIES_PICKS, dtype=torch.int32, device=scores.device)
    lower = (S.gate(scores, w.bias)[0] == picks).all(1)
    led.claim(
        f"{key}|ties",
        int((alike & lower).sum()) == rows,
        f"SGLang's router on the candidate's normed rows: {int(alike.sum())} of {rows} rows score each group's experts alike, {int(lower.sum())} pick {list(TIES_PICKS)} in this order",
        rows,
        tuple(scores.shape),
    )


def count_experts(led, key: str, w, ref: dict, got: dict, stats) -> None:
    """The rows whose experts are SGLang's (a count for the reader, no record)."""
    ids, weights = (
        tensor(got, "ids", ref["ids"]),
        tensor(got, "weights", ref["weights"]),
    )
    if ids is None or stats is None:
        return
    rows = int(ids.shape[0])
    same = (ids == ref["ids"]).all(1)
    as_set = (ids.sort(1).values == ref["ids"].sort(1).values).all(1)
    with_w = (
        same & (weights.view(torch.int32) == ref["weights"].view(torch.int32)).all(1)
        if weights is not None
        else torch.zeros_like(same)
    )
    top = (ref["logits"].sigmoid() + w.bias).topk(S.TOPK_EXPERTS + 1, dim=-1).values
    gap = (top[:, S.TOPK_EXPERTS - 1] - top[:, S.TOPK_EXPERTS]).tolist()
    other = [(r, gap[r]) for r in (~as_set).nonzero().flatten().tolist()]
    # how many rows of the step SGLang routes to each expert it picks: the experts of
    # 1, 2, ... rows (a launch's slots follow these)
    per = torch.bincount(ref["ids"].flatten().long(), minlength=S.EXPERTS)
    for c in per[per > 0].tolist():
        stats["slot_rows"][str(c)] = stats["slot_rows"].get(str(c), 0) + 1
    stats["rows"] += rows
    stats["in_order"] += int(same.sum())
    stats["as_a_set"] += int(as_set.sum())
    stats["with_weights"] += int(with_w.sum())
    stats["other"] += [{"key": key, "row": r, "gap": g} for r, g in other]
    led.note(
        f"{key}: experts identical to SGLang's: ids in SGLang's order {int(same.sum())} of {rows} rows, as a set {int(as_set.sum())}, ids and weights' bytes {int(with_w.sum())}"
        + (
            f"; rows with another expert (row, SGLang's gap between its 4th and 5th score): {[(r, f'{g:.2e}') for r, g in other[:8]]}"
            if other
            else ""
        )
    )


def rows_note(led, key: str, got, want, exact, ids) -> list:
    """The three rows whose error against the exact value is most above SGLang's, with
    their experts and how many rows of the step pick each (a note for the reader);
    returns every row's candidate / SGLang."""
    c, s = got.double(), want.double()
    ratio = (c - exact).norm(dim=1) / (s - exact).norm(dim=1).clamp_min(1e-300)
    parts = []
    for r in ratio.argsort(descending=True)[:3].tolist():
        differ = got[r].view(torch.int16) != want[r].view(torch.int16)
        steps = J.bf16_steps(got[r : r + 1], want[r : r + 1])[0]
        picked = [(int(e), int((ids == e).sum())) for e in ids[r]]
        parts.append(
            f"row {r}: candidate / SGLang {float(ratio[r]):.6f}; {int(differ.sum())} elements differ from SGLang's, the farthest {int(steps.max())} bf16 steps "
            f"at column {int(steps.argmax())}; its (expert, rows of the step that pick it) {picked}"
        )
    led.note(
        f"{key}: rows by their error against the exact value: " + " | ".join(parts)
    )
    return ratio.tolist()


def error_ratio(got, want, exact) -> float:
    """The candidate's error against the exact value over SGLang's, a whole step."""
    scale = exact.norm().clamp_min(1e-300)
    return float((got.double() - exact).norm() / scale) / max(
        float((want.double() - exact).norm() / scale), 1e-300
    )


def compare(
    led,
    key: str,
    args,
    w,
    i,
    ref: dict,
    got: dict,
    stats=None,
    special: bool = False,
    regular=None,
) -> int:
    """One step of the candidate against SGLang's on this rank; the same collective
    calls on every rank whatever the candidate returned. ``special``: the step's last
    request holds inputs that are not regular, and ``regular`` is the candidate's own
    output of the step without them; returns how many elements of SGLang's ``out`` are
    not finite."""
    rows = i.rows
    last = slice(rows - REQ, rows)
    by = J.Bytes(any_nan=special)  # declared bitwise on finite values
    bitwise = args.criterion == "bytes"  # the routed experts are held to SGLang's bytes
    names = [
        n
        for n in (SPECIAL_COMPARED if special else COMPARED)
        if not (bitwise and n in ("routed@exact", "routed@where"))
    ]
    for name in names + (["y|sum", "y", "out|sglang"] if bitwise else []):
        led.expect(
            f"{key}|{name}", None if (special or name.endswith("ranks")) else rows
        )
    led.compare(f"{key}|res_out", got.get("res_out"), ref["res_out"], by)
    led.compare(f"{key}|xn", got.get("xn"), ref["xn"], by)
    xn = tensor(got, "xn", ref["xn"])
    x = xn if xn is not None else ref["xn"]
    logits = tensor(got, "logits", ref["logits"])
    if special:
        want_logits = S.router_logits(
            x, w.gate
        )  # SGLang's scores on the candidate's normed rows
        led.compare(f"{key}|logits@where", got.get("logits"), want_logits, J.Where())
        fin = torch.isfinite(want_logits).all(1)
        if logits is None:
            led.error(f"{key}|logits", "no logits of SGLang's form")
        elif args.logits == "bytes":
            led.compare(f"{key}|logits", logits, want_logits, by)
        elif fin.any():
            xs = x[fin].double()
            led.compare(
                f"{key}|logits",
                logits[fin],
                None,
                J.Within(
                    xs @ w.gate.double().T,
                    (S.HIDDEN - 1) * 2.0**-24 * (xs.abs() @ w.gate.double().abs().T),
                    mantissa_bits=24,
                ),
            )
        else:
            led.claim(
                f"{key}|logits",
                True,
                "no row of SGLang's scores is finite: nothing to hold to the exact sum",
            )
    elif args.logits == "bytes":
        led.compare(
            f"{key}|logits", got.get("logits"), S.router_logits(x, w.gate), J.Bytes()
        )
    else:
        exact = x.double() @ w.gate.double().T
        slack = (S.HIDDEN - 1) * 2.0**-24 * (x.double().abs() @ w.gate.double().abs().T)
        led.compare(
            f"{key}|logits",
            got.get("logits"),
            None,
            J.Within(exact, slack, mantissa_bits=24),
        )
    if logits is not None:
        own_ids, own_weights = S.gate(logits.contiguous(), w.bias)
        led.compare(f"{key}|ids@own_logits", got.get("ids"), own_ids, J.Bytes())
        led.compare(f"{key}|weights@own_logits", got.get("weights"), own_weights, by)
    else:
        led.error(
            f"{key}|ids@own_logits",
            "no logits of the candidate to run SGLang's gate on",
        )
        led.error(
            f"{key}|weights@own_logits",
            "no logits of the candidate to run SGLang's gate on",
        )
    if not special:
        if args.ties:
            tied(led, key, w, x, rows)
        count_experts(led, key, w, ref, got, stats)
        if (
            args.logits == "bytes"
        ):  # the scores are SGLang's bits: so is the choice, end to end
            led.expect(f"{key}|experts", rows)
            ids_c, w_c = (
                tensor(got, "ids", ref["ids"]),
                tensor(got, "weights", ref["weights"]),
            )
            same = (
                (ids_c == ref["ids"]).all(1)
                if ids_c is not None
                else torch.zeros(rows, dtype=torch.bool, device=ref["ids"].device)
            )
            with_w = (
                same
                & (w_c.view(torch.int32) == ref["weights"].view(torch.int32)).all(1)
                if w_c is not None
                else torch.zeros_like(same)
            )
            led.claim(
                f"{key}|experts",
                int(with_w.sum()) == rows,
                f"{int(same.sum())} of {rows} rows pick SGLang's experts in SGLang's order, {int(with_w.sum())} with the bytes of SGLang's weights (end to end)",
                rows,
                tuple(ref["ids"].shape),
            )
    ids, weights = (
        tensor(got, "ids", ref["ids"]),
        tensor(got, "weights", ref["weights"]),
    )
    routed = tensor(got, "routed", ref["routed"])
    if (
        routed is not None
        and ids is not None
        and weights is not None
        and bool((ids >= 0).all())
        and bool((ids < S.EXPERTS).all())
    ):
        want, want_y = S.experts_picks(
            w.method, x, ids.contiguous(), weights.contiguous()
        )
        exact = None if bitwise else S.experts_exact(w.raw, x, ids, weights)
        if bitwise:
            # one level below the sum: a row's four products, f32. SGLang's are what
            # its method hands its own reduce, which is first held to be that (the
            # four added in the order of ids and rounded once are the method's
            # output); then the candidate's to them. A sum in another order can round
            # to SGLang's bf16 and still differ here
            summed = want_y[:, 0]
            for k in range(1, want_y.shape[1]):
                summed = summed + want_y[:, k]
            led.compare(f"{key}|y|sum", summed.to(want.dtype), want, by)
            led.compare(f"{key}|y", got.get("y"), want_y, by)
            # SGLang's bytes, on inputs that are not finite too: its NaN and Inf in
            # their places. Which bits a NaN has is not held on a special step: no
            # launch stores this sum as bf16, its adapter rounds the launch's f32 Y
            # (torch stores 7fc0 for the NaN that SGLang's Triton kernel stores as
            # 7fff), as the other stages declared bitwise are held there
            led.compare(f"{key}|routed", routed, want, by)
        elif special:
            led.compare(f"{key}|routed@where", routed, want, J.Where())
            _Exact().special_finite(
                led, f"{key}|routed", args.criterion, routed, want, exact, last
            )
        else:
            # a gate run judges the slack over all its steps (FOUR STAT); a step alone is held to the largest
            text = (
                args.criterion
                if args.seeds < GATE_SEEDS
                else f"exact:{args.stat['max']}"
            )
            _Exact().compare_exact(led, f"{key}|routed", text, routed, want, exact)
            by_row = rows_note(led, f"{key}|routed", routed, want, exact, ids)
            if stats is not None:
                stats["ratios"].append(error_ratio(routed, want, exact))
                stats["row_max"].append(max(by_row))
                stats["row_ratios"] += by_row
    else:
        if not bitwise:
            led.error(
                f"{key}|routed@{'where' if special else 'exact'}",
                "no routed sum, or no route in range, of the candidate to hold against the exact value",
            )
        led.error(f"{key}|routed", "no routed sum of the candidate")
        if bitwise:
            led.error(
                f"{key}|y",
                "no routed sum or route of the candidate to run SGLang's experts on",
            )
    shared = i.shared
    if (
        shared is None
    ):  # the shared expert is the candidate's to compute: SGLang's MLP on its normed rows
        want_shared = S.mlp(w.sgu, w.sdn, x)
        if "shared" not in got and "smid" in got:
            # a launch that adds the shared expert's sum into its partial shows the SwiGLU output it summed: that by
            # bytes, and the sum itself through ``out`` (the ranks' partials with SGLang's shared output)
            led.expect(f"{key}|smid", None if special else rows)
            led.compare(
                f"{key}|smid", got.get("smid"), S.swiglu(S.fp8_linear(w.sgu, x)), by
            )
        else:
            led.expect(f"{key}|shared", None if special else rows)
            led.compare(f"{key}|shared", got.get("shared"), want_shared, by)
        shared = tensor(got, "shared", want_shared)
        shared = shared if shared is not None else want_shared
    # the last all-reduce: every rank gathers the same things in the same order
    mine = (routed + shared) if routed is not None else torch.zeros_like(ref["partial"])
    parts = gather(mine)
    out = tensor(got, "out", ref["out"])
    outs = gather(out if out is not None else torch.zeros_like(ref["out"]))
    res = tensor(got, "res_out", ref["res_out"])
    ress = gather(res if res is not None else torch.zeros_like(ref["res_out"]))
    if routed is not None:
        led.compare(f"{key}|out", got.get("out"), rank_sum(parts).to(i.attn.device), by)
    else:
        led.error(
            f"{key}|out",
            "no routed sum of the candidate to add the ranks' partials from",
        )
    if bitwise:
        led.compare(f"{key}|out|sglang", got.get("out"), ref["out"], by)
    for name, every, have in (("out", outs, out), ("res_out", ress, res)):
        same = all(by.judge(e, every[0])[0] for e in every)
        led.claim(
            f"{key}|{name}|ranks",
            have is not None and same,
            f"the four ranks' {name}: {'the same bytes' if same else 'DIFFERENT bytes'}",
            shape=tuple(every[0].shape),
        )
    if special:
        if (
            rows > REQ
        ):  # the other requests' rows: what the candidate gave without the special values
            for name in ("out", "res_out"):
                led.expect(f"{key}|{name}@others")
                g, r = got.get(name), (regular or {}).get(name)
                if (
                    isinstance(g, torch.Tensor)
                    and isinstance(r, torch.Tensor)
                    and g.shape == r.shape
                ):
                    g, r = g[: rows - REQ], r[: rows - REQ]
                led.compare(f"{key}|{name}@others", g, r, J.Bytes())
        return int((J.classes(ref["out"]) != 0).sum())
    if out is not None and args.kind_now != "wide":
        m = J.metrics(out, ref["out"])
        led.note(
            f"{key}: out against SGLang's end to end: {json.dumps(m, default=float)}"
        )
    return 0


def compare_dense(
    led, key: str, args, w, i, ref: dict, got: dict, special=False, regular=None
) -> int:
    """One step of a dense half layer against SGLang's on this rank (``compare``'s
    collective calls, in its order). Every stage is bitwise; a special step's NaN may
    be a NaN of any bits (AITER's all-reduce writes its own)."""
    rows = i.rows
    by = J.Bytes(any_nan=special)
    # a launch that adds its MLP's output into the inter-card sum shows the SwiGLU
    # output it summed instead of the partial: that by bytes, and the sum through
    # ``out`` (the ranks' partials then SGLang's MLP on the candidate's normed rows)
    mid_only = "partial" not in got and "smid" in got
    for name in DENSE_COMPARED:
        if name == "partial" and mid_only:
            name = "smid"
        led.expect(
            f"{key}|{name}", None if (special or name.endswith("ranks")) else rows
        )
    led.compare(f"{key}|res_out", got.get("res_out"), ref["res_out"], by)
    led.compare(f"{key}|xn", got.get("xn"), ref["xn"], by)
    xn = tensor(got, "xn", ref["xn"])
    x = xn if xn is not None else ref["xn"]
    want = S.mlp(w.dgu, w.ddn, x)  # SGLang's MLP on the candidate's normed rows
    if mid_only:
        led.compare(
            f"{key}|smid", got.get("smid"), S.swiglu(S.fp8_linear(w.dgu, x)), by
        )
        partial = want
    else:
        led.compare(f"{key}|partial", got.get("partial"), want, by)
        partial = tensor(got, "partial", ref["partial"])
    parts = gather(partial if partial is not None else torch.zeros_like(ref["partial"]))
    out = tensor(got, "out", ref["out"])
    outs = gather(out if out is not None else torch.zeros_like(ref["out"]))
    res = tensor(got, "res_out", ref["res_out"])
    ress = gather(res if res is not None else torch.zeros_like(ref["res_out"]))
    if partial is not None:
        led.compare(f"{key}|out", got.get("out"), rank_sum(parts).to(i.attn.device), by)
    else:
        led.error(
            f"{key}|out", "no partial of the candidate to add the ranks' partials from"
        )
    led.compare(f"{key}|out|sglang", got.get("out"), ref["out"], by)
    for name, every, have in (("out", outs, out), ("res_out", ress, res)):
        same = all(by.judge(e, every[0])[0] for e in every)
        led.claim(
            f"{key}|{name}|ranks",
            have is not None and same,
            f"the four ranks' {name}: {'the same bytes' if same else 'DIFFERENT bytes'}",
            shape=tuple(every[0].shape),
        )
    if special:
        if (
            rows > REQ
        ):  # the other requests' rows: the candidate's own without the special values
            for name in ("out", "res_out"):
                led.expect(f"{key}|{name}@others")
                g, r = got.get(name), (regular or {}).get(name)
                if (
                    isinstance(g, torch.Tensor)
                    and isinstance(r, torch.Tensor)
                    and g.shape == r.shape
                ):
                    g, r = g[: rows - REQ], r[: rows - REQ]
                led.compare(f"{key}|{name}@others", g, r, J.Bytes())
        # what the special values left in SGLang's residual sum or its output
        return int(
            (J.classes(ref["out"]) != 0).sum() + (J.classes(ref["res_out"]) != 0).sum()
        )
    return 0


class _ExactHeads(_Exact):
    exact_group = S.HEAD_DIM


LAYER_COMPARED = (
    "res_new",
    "q",
    "idx_q",
    "state:k",
    "state:v",
    "state:idx_k",
    "topk_idx",
    "attn@exact",
    "attn",
)


def compare_layer(led, key: str, args, ctx, i, got: dict) -> None:
    """A whole layer's step of the candidate (which wrote ``i.pools``) against SGLang's,
    stage by stage on the candidate's own output of the stage before."""
    w, stock, st, rows = ctx.weights, ctx.stock, i.step, i.rows
    attn_bytes = args.attn == "bytes"  # a core that follows SGLang's split: its bytes
    for name in LAYER_COMPARED:
        if name == "attn@exact" and attn_bytes:
            continue
        led.expect(f"{key}|{name}", None if name.startswith("state:") else rows)
    # the front, on the same input and caches of its own
    ref_i = SimpleNamespace(**vars(i))
    ref_i.pools = i.fresh()
    head = stock.front_attn(ref_i)
    for name in ("res_new", "q", "idx_q"):
        led.compare(f"{key}|{name}", got.get(name), head[name], J.Bytes())
    for name in ("k", "v", "idx_k"):
        led.compare(f"{key}|state:{name}", i.pools[name], ref_i.pools[name], J.Bytes())

    def own(name):
        t = tensor(got, name, head[name])
        return t if t is not None else head[name]

    # the selection and the attention, on what the candidate has in its caches
    q, idx_q = own("q"), own("idx_q")
    topk = S.select(
        idx_q,
        i.pools["idx_k"],
        st.req_to_token,
        st.row_seq_lens,
        st.row_req,
        st.max_kv_len,
        st.page_size,
    ).contiguous()
    led.compare(f"{key}|topk_idx", got.get("topk_idx"), topk[0], J.Bytes())
    want = S.sparse_attn(
        q,
        i.pools["k"],
        i.pools["v"],
        st.req_to_token,
        st.row_seq_lens,
        st.row_req,
        topk,
        st.page_size,
    )
    if attn_bytes:
        led.compare(f"{key}|attn", got.get("attn"), want, J.Bytes())
    else:
        _ExactHeads().compare_exact(
            led,
            f"{key}|attn",
            "exact",
            got.get("attn"),
            want,
            G.sparse_exact(st, q, topk, i.pools["k"], i.pools["v"]),
        )
    # the FFN half from the candidate's attention output and residual
    attn, residual = own("attn"), own("res_new")
    compare(
        led,
        key,
        args,
        w,
        SimpleNamespace(rows=rows, attn=attn, shared=None),
        stock.ffn(attn, residual),
        got,
        ctx.stats,
    )


SPAN_COMPARED = (
    "attn",
    "state:k",
    "state:v",
    "res_new",
    "q",
    "idx_q",
    "state:k2",
    "state:v2",
    "state:idx_k2",
    "topk_idx",
)
# what the twice, rows and graph checks hold of a step
FINALS = ("out", "res_out")
SPAN_FINALS = ("out", "res_out", "res_new", "q", "topk_idx")


def compare_span(
    led, key: str, args, ctx, i, got: dict, special: bool = False, regular=None
) -> int:
    """A span's step of the candidate (which wrote the next layer's caches in
    ``i.pools``) against SGLang's, stage by stage on the candidate's own output of the
    stage before. ``special``: the step's last request holds values that are not
    regular (in its q, its residual, or a key or value its rows attend to), and
    ``regular`` is the candidate's own output of the step without them; returns how
    many elements of SGLang's attention output, residual sum and ``out`` are not
    finite."""
    w, stock, st, rows = ctx.weights, ctx.stock, i.step, i.rows
    attn_bytes = args.attn == "bytes" or special  # a special step: SGLang's bytes
    for name in SPAN_COMPARED + (() if attn_bytes else ("attn@exact",)):
        led.expect(
            f"{key}|{name}", None if (special or name.startswith("state:")) else rows
        )
    # the attention, on the step's q, caches and blocks
    want = stock.span_core(i)
    if attn_bytes:
        led.compare(f"{key}|attn", got.get("attn"), want, J.Bytes())
    else:
        _ExactHeads().compare_exact(
            led,
            f"{key}|attn",
            "exact",
            got.get("attn"),
            want,
            G.sparse_exact(st, i.q, i.topk[None], i.pools["k"], i.pools["v"]),
        )
    attn = tensor(got, "attn", want)
    attn = attn if attn is not None else want
    # the FFN half from the candidate's attention output and the step's residual
    half = stock.half(attn, i.residual)
    like = SimpleNamespace(rows=rows, attn=attn, shared=None)
    if getattr(w, "dense", False):
        compare_dense(led, key, args, w, like, half, got, special, regular)
    else:
        compare(
            led,
            key,
            args,
            w,
            like,
            half,
            got,
            None if special else ctx.stats,
            special,
            regular,
        )
    # the next layer's front and selection, from the candidate's output and residual
    out = tensor(got, "out", half["out"])
    res_out = tensor(got, "res_out", half["res_out"])
    ref_pools = i.fresh()
    head = stock.span_front(
        i,
        out if out is not None else half["out"],
        res_out if res_out is not None else half["res_out"],
        ref_pools,
    )
    for name in ("res_new", "q", "idx_q"):
        led.compare(f"{key}|{name}", got.get(name), head[name], J.Bytes())
    # the layer's caches as they were, the next layer's with the step's rows
    for name in ("k", "v", "k2", "v2", "idx_k2"):
        led.compare(f"{key}|state:{name}", i.pools[name], ref_pools[name], J.Bytes())
    idx_q = tensor(got, "idx_q", head["idx_q"])
    topk = S.select(
        idx_q if idx_q is not None else head["idx_q"],
        i.pools["idx_k2"],
        st.req_to_token,
        st.row_seq_lens,
        st.row_req,
        st.max_kv_len,
        st.page_size,
    ).contiguous()
    led.compare(f"{key}|topk_idx", got.get("topk_idx"), topk[0], J.Bytes())
    if not special:
        return 0
    if rows > REQ:  # the other requests' rows: the candidate's own without the values
        for name in ("res_new", "q", "topk_idx"):
            led.expect(f"{key}|{name}@others")
            g, r = got.get(name), (regular or {}).get(name)
            if (
                isinstance(g, torch.Tensor)
                and isinstance(r, torch.Tensor)
                and g.shape == r.shape
            ):
                g, r = g[: rows - REQ], r[: rows - REQ]
            led.compare(f"{key}|{name}@others", g, r, J.Bytes())
    # what the values left in SGLang's own span: in its attention output (o_proj
    # turns a NaN there into finite values), its residual sum or its output
    return sum(
        int((J.classes(t) != 0).sum()) for t in (want, half["res_out"], half["out"])
    )


def compare_entry(led, key: str, args, ctx, i, got: dict) -> None:
    """The entry's step of the candidate (which wrote layer 0's caches in
    ``i.pools``) against SGLang's: the embeddings by the bytes of SGLang's lookup
    and all-reduce, the same on every rank; then layer 0's front and selection on the
    candidate's own embeddings and index q."""
    stock, st, rows = ctx.stock, i.step, i.rows
    for name in ENTRY_COMPARED:
        led.expect(f"{key}|{name}", None if "state:" in name or "|" in name else rows)
    want = stock.embed(i)
    led.compare(f"{key}|res_new", got.get("res_new"), want, J.Bytes())
    emb = tensor(got, "res_new", want)
    every = gather(emb if emb is not None else torch.zeros_like(want))
    same = all(J.Bytes().judge(e, every[0])[0] for e in every)
    led.claim(
        f"{key}|res_new|ranks",
        emb is not None and same,
        f"the ranks' embeddings: {'the same bytes' if same else 'DIFFERENT bytes'}",
        shape=tuple(every[0].shape),
    )
    ref_pools = i.fresh()
    head = stock.entry_front(i, emb if emb is not None else want, ref_pools)
    for name in ("q", "idx_q"):
        led.compare(f"{key}|{name}", got.get(name), head[name], J.Bytes())
    for name in ("k", "v", "idx_k"):
        led.compare(f"{key}|state:{name}", i.pools[name], ref_pools[name], J.Bytes())
    idx_q = tensor(got, "idx_q", head["idx_q"])
    topk = S.select(
        idx_q if idx_q is not None else head["idx_q"],
        i.pools["idx_k"],
        st.req_to_token,
        st.row_seq_lens,
        st.row_req,
        st.max_kv_len,
        st.page_size,
    ).contiguous()
    led.compare(f"{key}|topk_idx", got.get("topk_idx"), topk[0], J.Bytes())


def compare_last(
    led, key: str, args, ctx, i, got: dict, special: bool = False, regular=None
) -> int:
    """The last layer's step of the candidate against SGLang's, stage by stage on the
    candidate's own output of the stage before: the attention, the FFN half, then the
    model's norm on the candidate's ``out`` and ``res_out``. ``special``, ``regular``
    and what it returns: as ``compare_span``."""
    w, stock, rows = ctx.weights, ctx.stock, i.rows
    for name in ("attn", "res_new", "hidden", "state:k", "state:v"):
        led.expect(
            f"{key}|{name}", None if (special or name.startswith("state:")) else rows
        )
    # the attention, on the step's q, caches and blocks: the core of a launch that
    # takes the last layer is the bitwise one
    want = stock.span_core(i)
    led.compare(f"{key}|attn", got.get("attn"), want, J.Bytes())
    attn = tensor(got, "attn", want)
    attn = attn if attn is not None else want
    # the FFN half from the candidate's attention output and the step's residual
    half = stock.half(attn, i.residual)
    like = SimpleNamespace(rows=rows, attn=attn, shared=None)
    compare(
        led,
        key,
        args,
        w,
        like,
        half,
        got,
        None if special else ctx.stats,
        special,
        regular,
    )
    # the model's norm, from the candidate's output and residual
    out = tensor(got, "out", half["out"])
    res_out = tensor(got, "res_out", half["res_out"])
    tail = stock.final(
        out if out is not None else half["out"],
        res_out if res_out is not None else half["res_out"],
    )
    for name in ("res_new", "hidden"):  # by bytes on a special step too, as a span's
        led.compare(f"{key}|{name}", got.get(name), tail[name], J.Bytes())
    # the layer's caches as they were
    ref_pools = i.fresh()
    for name in ("k", "v"):
        led.compare(f"{key}|state:{name}", i.pools[name], ref_pools[name], J.Bytes())
    if not special:
        return 0
    if rows > REQ:  # the other requests' rows: the candidate's own without the values
        for name in ("res_new", "hidden"):
            led.expect(f"{key}|{name}@others")
            g, r = got.get(name), (regular or {}).get(name)
            if (
                isinstance(g, torch.Tensor)
                and isinstance(r, torch.Tensor)
                and g.shape == r.shape
            ):
                g, r = g[: rows - REQ], r[: rows - REQ]
            led.compare(f"{key}|{name}@others", g, r, J.Bytes())
    return sum(
        int((J.classes(t) != 0).sum()) for t in (want, half["res_out"], half["out"])
    )


def against_sglang(led, key: str, args, ctx, i, got: dict, ref=None) -> None:
    """A step's outputs of the candidate (``got``, on the inputs ``i``, whose caches
    it wrote) against SGLang's own ops on those inputs: the segment's records under
    ``key``. ``ref``: SGLang's half layer on them, where it was run already."""
    w, stock = ctx.weights, ctx.stock
    if args.segment == "ffn":
        ref = stock.step(i) if ref is None else ref
        compare(led, key, args, w, i, ref, got, ctx.stats)
    elif args.segment == "dense":
        ref = stock.step(i) if ref is None else ref
        compare_dense(led, key, args, w, i, ref, got)
    elif args.segment == "span":
        compare_span(led, key, args, ctx, i, got)
    elif args.segment == "last":
        compare_last(led, key, args, ctx, i, got)
    elif args.segment == "entry":
        compare_entry(led, key, args, ctx, i, got)
    else:
        compare_layer(led, key, args, ctx, i, got)


def planned_looks(args, ctx, cand) -> int:
    """The looks the rank's fence comes to over ``run_checks``, from the run's plan
    and not from what ran: the eager steps of the candidate and of the candidate it
    is held against, each a step's looks of its own (``looks``: its launches in the
    fence; 0: none there), and one look a replay of the candidate's graphs. Counted
    for the segments whose scenarios are their contexts (a whole layer, a span, the
    last layer, the entry): the candidates that take a fence are theirs."""
    if args.segment not in ("layer", "span", "last", "entry"):
        raise SystemExit(
            f"--segment {args.segment}: the fence's looks are counted for the "
            "segments with a context (layer, span, last, entry)"
        )
    checks, widths = args.checks.split(","), len(ctx.widths)
    # (a capture's steps are one scenario; else one a context)
    scenes = 1 if args.inputs.startswith("real:") else len(args.contexts.split(","))
    mine, theirs, replays = scenes * widths, 0, 0  # every scenario's step a width
    if ctx.against is not None and "compare" in checks:
        theirs += scenes * widths
    if "special" in checks:  # the first scenario's: a step a case and width
        cases = widths * len(specials(args))
        mine += cases
        if ctx.against is not None and args.segment in ("span", "last"):
            theirs += cases
    if "twice" in checks:
        mine += scenes * widths
    if "graph" in checks:
        # the first scenario's, a graph a width: a step ahead of the capture (the
        # captured one runs nothing), then every replay and an eager step after it
        for rows in ctx.widths:
            n = 1 + len(REPLAYS[rows // REQ][: args.replays])
            mine, replays = mine + 1 + n, replays + n
    a_step = int(getattr(cand, "looks", 0))
    other = int(getattr(ctx.against, "looks", 0))
    return mine * a_step + theirs * other + (replays if a_step else 0)


def worker(rank: int, init_method: str, args, out_dir: str) -> None:
    import torch.distributed as dist

    single = RING is not None
    if not single:
        torch.cuda.set_device(rank)
    dev = torch.device("cuda:0" if single else f"cuda:{rank}")
    log = (
        open(os.path.join(out_dir, f"{args.log}.rank{rank}.log"), "w")
        if out_dir
        else None
    )

    class Tee:
        def write(self, text):
            if log:
                log.write(text)
            if rank == 0:
                sys.stdout.write(text)

        def flush(self):
            if log:
                log.flush()
            sys.stdout.flush()

    led = J.Ledger(f"four cards, rank {rank}, candidate {args.candidate}", out=Tee())
    t0 = time.time()
    weights = rank_weights(
        args, rank, dev
    )  # the checkpoint is read before the ranks meet
    group = None
    if not single:
        dist.init_process_group(
            "gloo", world_size=TP, rank=rank, init_method=init_method
        )
        group = dist.group.WORLD
    widths = [int(v) for v in args.widths.split(",")]
    stock = Stock(rank, dev, group, weights)
    ctx = SimpleNamespace(
        rank=rank,
        tp=TP,
        device=dev,
        group=group,
        widths=widths,
        weights=weights,
        stock=stock,
        fault=args.fault,
        stop=bool(args.stop),
        deadline=args.deadline,
        args=args,
        # for a candidate that runs its launches in a fence (not a stalled launch's)
        fence=None if (args.fault or args.failstop) else GD.Fence(dev),
        stats={
            "rows": 0,
            "in_order": 0,
            "as_a_set": 0,
            "with_weights": 0,
            "slot_rows": {},
            "step_ms": {},
            "other": [],
            "ratios": [],
            "row_max": [],
            "row_ratios": [],
        },
    )
    cand = load_candidate(args.candidate, ctx)
    if args.lag and getattr(cand, "lagged", "") != args.lag:
        raise SystemExit(f"--lag {args.lag}: {args.candidate} built no launch with it")
    ctx.against = load_candidate(args.against, ctx) if args.against else None
    # the fence, where a candidate put its buffers into it: its self-proof ahead of
    # the first step, and the looks this run's plan comes to, announced with the
    # run's other records
    fence = ctx.fence if ctx.fence is not None and ctx.fence.blocks else None
    ctx.fence = fence
    if fence is not None:
        fence.planted()
        fence.announce(led, planned_looks(args, ctx, cand))
    # every eager step's wall time, by who ran it (the main process prints rank 0's)
    seen = []
    for who, runner in (
        ("SGLang's own ops", stock),
        ("the candidate", cand),
        ("the candidate it is held against", ctx.against),
    ):
        if runner is not None and all(runner is not r for r in seen):
            seen.append(runner)
            timed(runner, ctx.stats["step_ms"].setdefault(who, []))
    led.note(
        f"rank {rank} on {torch.cuda.get_device_properties(dev).gcnArchName}: built in {time.time() - t0:.1f} s; {S.env_facts()}"
    )
    barrier()  # every rank holds its card and its kernels before any step waits on a peer
    # an exception ends this rank's process and the launcher ends the others: nothing waits on a rank that left
    if args.failstop:
        failstop_steps(args, ctx, cand, out_dir)  # does not return
    if args.fault:
        fault_check(led, args, ctx, cand)
    else:
        run_checks(led, args, ctx, cand)
        words = cand.errors()
        led.claim(
            "errors", not any(words.values()), f"the candidate's error words {words}"
        )
    if fence is not None:
        fence.settle(led)
    barrier()
    torch.cuda.synchronize()
    if ctx.against is not None and ctx.against is not stock:
        ctx.against.close()
    if cand is not stock:
        cand.close()
    stock.close()
    passed = led.verdict()
    if out_dir:
        with open(os.path.join(out_dir, f"{args.log}.rank{rank}.json"), "w") as f:
            json.dump(
                {
                    "rank": rank,
                    "passed": passed,
                    "records": led.records,
                    "missing": led.missing(),
                    "experts": ctx.stats,
                },
                f,
                indent=1,
                default=str,
            )
    if log:
        log.close()
    if not single:
        dist.destroy_process_group()


def single_card(args, out_dir: str) -> None:
    """``--single``: the four ranks as threads of this process."""
    global RING
    RING = Ring()
    failed = []

    def run(rank):
        RING.local.rank = rank
        RING.run.acquire()
        try:
            worker(rank, "", args, out_dir)
        except BaseException as e:  # noqa: BLE001 - the other ranks must not wait for this one
            failed.append((rank, e))
            RING.meet.abort()
        finally:
            with contextlib.suppress(RuntimeError):
                RING.run.release()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(TP)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    first = [e for _, e in failed if not isinstance(e, threading.BrokenBarrierError)]
    if failed:
        raise first[0] if first else failed[0][1]


def same_as(led, key: str, other, i, got: dict, i_other) -> None:
    """The step's outputs of the candidate (``got``, on the inputs ``i``) against the
    second candidate's on its own copy of the step (``i_other``): the same tensors, the
    same bytes; and of a whole layer the cache rows the step wrote."""
    theirs = other.step(i_other)
    torch.cuda.synchronize()
    names = sorted(
        k
        for k in set(got) | set(theirs)
        if isinstance(got.get(k), torch.Tensor)
        or isinstance(theirs.get(k), torch.Tensor)
    )
    for name in names:
        led.expect(f"{key}|{name}")
        led.compare(f"{key}|{name}", got.get(name), theirs.get(name), J.Bytes())
    if i.step is not None:
        loc = i.step.out_cache_loc
        for pool in sorted(i.pools):
            led.expect(f"{key}|state:{pool}")
            led.compare(
                f"{key}|state:{pool}",
                i.pools[pool][loc],
                i_other.pools[pool][i_other.step.out_cache_loc],
                J.Bytes(),
            )
    led.claim(
        f"{key}|compared",
        bool(names),
        f"{len(names)} tensors of the two candidates: {', '.join(names)}",
    )


def run_checks(led, args, ctx, cand) -> None:

    rank, dev, w, stock = ctx.rank, ctx.device, ctx.weights, ctx.stock
    checks = args.checks.split(",")
    finals = {"span": SPAN_FINALS, "last": LAST_FINALS, "entry": ENTRY_FINALS}.get(
        args.segment, FINALS
    )
    spanned = {"span": compare_span, "last": compare_last}.get(args.segment)
    alone = {}
    made = []
    shown = {}  # special case -> [runs, runs that left a NaN or an Inf in SGLang's out]
    for name, kind, make, nth in scenarios(args, ctx):
        made.append((name, kind, make))
        args.kind_now = kind
        for rows in ctx.widths:
            n = rows // REQ
            base = f"w{rows}|{name}"
            i = make(ORDERS[n])
            ref = stock.step(i) if args.segment in ("ffn", "dense") else None
            got = cand.step(i)
            torch.cuda.synchronize()
            got = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in got.items()
            }
            if ctx.against is not None and "compare" in checks:
                same_as(led, f"same|{base}", ctx.against, i, got, make(ORDERS[n]))
            if "compare" in checks:
                against_sglang(led, f"compare|{base}", args, ctx, i, got, ref)
            if "special" in checks and len(made) == 1 and spanned is not None:
                for sp in specials(args):
                    i_s = make(ORDERS[n])
                    spoil_step(i_s, sp, rank, args.seed)
                    got_s = cand.step(i_s)
                    torch.cuda.synchronize()
                    got_s = {
                        k: (v.clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in got_s.items()
                    }
                    if ctx.against is not None:
                        i_o = make(ORDERS[n])
                        spoil_step(i_o, sp, rank, args.seed)
                        same_as(
                            led,
                            f"same|special|{base}|{sp}",
                            ctx.against,
                            i_s,
                            got_s,
                            i_o,
                        )
                    n_bad = spanned(
                        led, f"special|{base}|{sp}", args, ctx, i_s, got_s, True, got
                    )
                    seen = shown.setdefault(sp, [0, 0])
                    seen[0] += 1
                    seen[1] += n_bad > 0
            elif "special" in checks and len(made) == 1:  # at the first kind
                for sp in specials(args):
                    i_s = make(ORDERS[n])
                    spoil_step(i_s, sp, rank, args.seed)
                    ref_s = stock.step(i_s)
                    got_s = cand.step(i_s)
                    torch.cuda.synchronize()
                    got_s = {
                        k: (v.clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in got_s.items()
                    }
                    n_bad = (compare_dense if args.segment == "dense" else compare)(
                        led,
                        f"special|{base}|{sp}",
                        args,
                        w,
                        i_s,
                        ref_s,
                        got_s,
                        special=True,
                        regular=got,
                    )
                    seen = shown.setdefault(sp, [0, 0])
                    seen[0] += 1
                    seen[1] += n_bad > 0
            if "twice" in checks and nth == 0:
                again = cand.step(i)
                torch.cuda.synchronize()
                for out in finals:
                    led.compare(
                        f"twice|{base}|{out}", again.get(out), got.get(out), J.Bytes()
                    )
            if "rows" in checks and nth == 0 and not args.inputs.startswith("real:"):
                place = ORDERS[n].index(0)
                mine = {
                    out: got[out][place * REQ : (place + 1) * REQ]
                    for out in finals
                    if isinstance(got.get(out), torch.Tensor)
                }
                head = args.rows_head[rows]  # the first width of this width's group
                if rows == head:
                    alone[name, head] = mine
                elif (name, head) not in alone:
                    led.error(
                        f"rows|{base}",
                        f"the rows check needs the {head}-row step first (--widths {head},...)",
                    )
                else:
                    for out in finals:
                        led.compare(
                            f"rows|{base}|request0@{place}|{out}",
                            mine.get(out),
                            alone[name, head].get(out),
                            J.Bytes(),
                        )
    if ctx.stats["ratios"]:
        r = sorted(ctx.stats["ratios"])
        limit = float(args.criterion.partition(":")[2] or 1.0)
        led.note(
            f"routed experts, error against the exact value, candidate / SGLang, over this rank's {len(r)} steps: median {r[len(r) // 2]:.6f}, "
            f"largest {r[-1]:.6f}, above {limit:g}: {sum(v > limit for v in r)}; the largest of a row {max(ctx.stats['row_max']):.6f}"
        )
    if ctx.stats["rows"]:
        st = ctx.stats
        led.note(
            f"experts identical to SGLang's over the compared steps: ids in SGLang's order {st['in_order']} of {st['rows']} rows, as a set {st['as_a_set']}, "
            f"ids and weights' bytes {st['with_weights']}; rows with another expert: {len(st['other'])}"
        )
    if "special" in checks:
        bad = [sp for sp in shown if sp.partition(":")[2] in C.BITS]
        hit = [sp for sp in bad if shown[sp][1]]
        led.note(
            "special cases, steps that left a NaN or an Inf in SGLang's out: "
            + ", ".join(f"{sp} {b}/{a}" for sp, (a, b) in shown.items())
        )
        led.claim(
            "special|shown",
            bool(hit) or not bad,
            f"{len(hit)} of the {len(bad)} NaN and Inf cases left a NaN or an Inf in SGLang's own {'attention output, residual or out' if spanned is not None else 'out'} at least once",
        )
    if "graph" in checks:
        name, kind, make = made[0]
        args.kind_now = kind
        graph_check(led, args, ctx, cand, name, make, finals)


def graph_check(led, args, ctx, cand, name: str, make, finals) -> None:
    """A CUDA graph captured on one step a width (``ORDERS``), replayed on that step
    and then on the steps of ``REPLAYS``, their inputs copied into the tensors the
    graph was captured on. Every replay: all the step returned and the caches it wrote
    against SGLang's own ops run eagerly on the step's inputs, then against the
    candidate's own eager step from the same caches; what the replay handed on is
    finite, and other bytes than the replay before it gave.

    A segment with a context (a whole layer, a span, the last layer, the entry):
    nothing is put back between the steps. The graph's caches keep what the replays
    wrote; SGLang's ops write caches of their own, step after step; and a request that
    comes again has kept rows of the step before (``KEPT``), so its rows attend to
    rows an earlier replay wrote, at a longer prefix and with inputs of this step's
    own. The two sets of caches are held to the same bytes, whole, after every step."""
    dev = ctx.device
    capture = getattr(cand, "capture", None)
    # the look of the candidate's fence around a replay, where it has one
    replaying = getattr(cand, "replaying", None)
    rolled = args.segment in ("layer", "span", "last", "entry")
    # the layer's own K and V of a span: a stage before the launch wrote the step's rows
    filled = args.segment in ("span", "last")
    # the replays' steps stay out of the run's statistics of its compared steps
    apart = SimpleNamespace(**vars(ctx))
    apart.stats = {k: type(v)() for k, v in ctx.stats.items()}

    def inputs_of(world, after, reqs):
        if rolled:
            return context_inputs(args, ctx, world, after, reqs)
        return make(reqs)

    for rows in ctx.widths:
        n = rows // REQ
        base = f"w{rows}|{name}"
        world = after = now = None
        grown, runs = [], []
        if rolled:
            prefixes = K.prefixes_of(name)
            world = C.World(prefixes, dev, seed=args.seed, rows_per_req=REQ + ROOM)
            if args.segment == "span":
                after = C.World(
                    prefixes,
                    dev,
                    seed=args.seed,
                    fill_seed=args.seed + 1,
                    rows_per_req=REQ + ROOM,
                )
            grown, runs = [0] * len(prefixes), [0] * len(prefixes)
        static = graph = held = before = None
        for j, reqs in enumerate([ORDERS[n], *REPLAYS[n][: args.replays]]):
            key = f"graph|{base}|step{j}"
            if rolled:
                now = Later(world, grown, j)
                if filled:
                    now.fill_step_rows()
            other = inputs_of(now, after, reqs)
            if j == 0:
                static = inputs_of(now, after, reqs)
            else:
                for field in STEP_FIELDS:
                    if isinstance(getattr(static, field, None), torch.Tensor):
                        getattr(static, field).copy_(getattr(other, field))
                if static.step is not None:  # the step's metadata: fixed buffers too
                    for field in C.STEP_TENSORS:
                        getattr(static.step, field).copy_(getattr(other.step, field))
                if filled:
                    for pool in ("k", "v"):
                        static.pools[pool].copy_(getattr(world, pool))
            pools = static.pools if static.step is not None else None
            if pools is not None:  # the eager step: from the graph's caches as they are
                other.pools = {p: t.clone() for p, t in pools.items()}
            if j == 0:
                cand.step(static)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with capture() if capture is not None else contextlib.nullcontext():
                    with K.capturing(graph):  # the collector held off (check_gfx942.py)
                        held = cand.step(static)
            barrier()
            with (
                replaying(f"{key}, the replay")
                if replaying is not None
                else contextlib.nullcontext()
            ):
                graph.replay()
            torch.cuda.synchronize()
            replayed = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in held.items()
            }
            # a row that attended to a slot nobody wrote would show here: the caches
            # hold NaN wherever no prefix and no step has written
            wild = [
                out
                for out in finals
                if isinstance(replayed.get(out), torch.Tensor)
                and replayed[out].is_floating_point()
                and not bool(torch.isfinite(replayed[out].float()).all())
            ]
            led.claim(
                f"{key}|finite",
                not wild,
                "every value the replay handed on is finite"
                + (f": NOT in {', '.join(wild)}" if wild else ""),
                rows,
            )
            # SGLang's own ops on this step's inputs, eager, on caches of their own
            seen = SimpleNamespace(**vars(other))
            if pools is not None:
                own = {
                    p: getattr(after if p.endswith("2") else world, p.rstrip("2"))
                    for p in pools
                }
                seen.pools, seen.fresh = pools, (lambda own=own: own)
            against_sglang(led, f"{key}|sglang", args, apart, seen, replayed)
            # the candidate's own eager step
            eager = cand.step(other)
            torch.cuda.synchronize()
            for out in finals:
                led.compare(
                    f"{key}|{out}", replayed.get(out), eager.get(out), J.Bytes()
                )
                if j and isinstance(replayed.get(out), torch.Tensor):
                    led.claim(
                        f"{key}|{out}|other-values",
                        not J.same_bytes(replayed[out], before[out]),
                        "this replay gave other bytes than the replay before it",
                        rows,
                        tuple(replayed[out].shape),
                    )
            if pools is not None:
                for pool in sorted(pools):
                    led.compare(
                        f"{key}|state:{pool}", pools[pool], other.pools[pool], J.Bytes()
                    )
            before = replayed
            for r in reqs if rolled else ():
                if runs[r] < len(KEPT):
                    grown[r] += KEPT[runs[r]]
                runs[r] += 1
        del graph, held


def fault_check(led, args, ctx, cand) -> None:
    """``--fault RANK:SITE:AFTER`` on a candidate built with stop=False: AFTER clean
    steps, then the step whose wait stalls."""

    f_rank, site, after = (int(v) for v in (args.fault.split(":") + ["0", "0"])[:3])
    rank, dev = ctx.rank, ctx.device
    rows = ctx.widths[0]
    held = "res_new" if args.segment == "entry" else "res_out"
    if args.segment in ("span", "last", "entry"):  # its caches: SGLang's on a copy
        make = next(iter(scenarios(args, ctx)))[2]
        i = make(ORDERS[rows // REQ])
        ref = ctx.stock.step(make(ORDERS[rows // REQ]))
    else:
        i = step_inputs(
            args.seed, ORDERS[rows // REQ], "randn", rank, dev, args.segment == "dense"
        )
        ref = ctx.stock.step(i)
    for n in range(after):
        got = cand.step(i)
        torch.cuda.synchronize()
        words = cand.errors()
        led.claim(
            f"fault|clean{n}|errors",
            not any(words.values()),
            f"before the stall: error words {words}",
        )
        led.compare(f"fault|clean{n}|{held}", got.get(held), ref[held], J.Bytes())
    barrier()
    t0 = time.time()
    cand.step(i)
    torch.cuda.synchronize()
    took = time.time() - t0
    words = cand.errors()
    led.note(
        f"fault: rank {rank} after the step in which rank {f_rank}'s wait {site} stalled: error words {words}, the step took {took:.1f} s"
    )
    if rank == f_rank:
        # the word names the last wait of this card that timed out: waits that started before the stalled one do too
        led.claim(
            "fault|stalled|deadline-word",
            bool(words.get("deadline")),
            f"the stalled rank's deadline word {words.get('deadline')} (its wait {site} stalled)",
        )
    led.claim(
        f"fault|stalled|rank{rank}|in-time",
        took <= args.deadline + args.margin,
        f"the step ended {took:.1f} s after it started (deadline {args.deadline} s + {args.margin} s)",
    )
    # a rank that needed nothing more from the stalled one finished that step: it meets the failure at its next wait
    barrier()
    t0 = time.time()
    cand.step(i)
    torch.cuda.synchronize()
    took = time.time() - t0
    words = cand.errors()
    led.claim(
        f"fault|next|rank{rank}|stopped",
        any(words.values()),
        f"after one more step: error words {words}",
    )
    led.claim(
        f"fault|next|rank{rank}|in-time",
        took <= args.deadline + args.margin,
        f"that step ended {took:.1f} s after it started",
    )


def failstop_steps(args, ctx, cand, out_dir: str) -> None:
    """``--failstop``: AFTER clean steps, then the stalled step and one more; every event
    goes to this rank's marks file at once. The process leaves with ``os._exit``: 3
    when a step raised (the launch was stopped), 0 when both steps finished (the
    launches ran on)."""

    f_rank, site, after = (int(v) for v in (args.fault.split(":") + ["0", "0"])[:3])
    rank = ctx.rank
    marks = open(os.path.join(out_dir, f"{args.log}.rank{rank}.marks"), "w")

    def mark(what, **kw):
        marks.write(
            json.dumps({"t": time.time(), "what": what, **kw}, default=str) + "\n"
        )
        marks.flush()
        os.fsync(marks.fileno())

    reqs = ORDERS[ctx.widths[0] // REQ]
    if args.segment in ("span", "last", "entry"):  # that launch's step, its caches too
        i = next(iter(scenarios(args, ctx)))[2](reqs)
    else:
        i = step_inputs(args.seed, reqs, "randn", rank, ctx.device)
    for n in range(after):
        cand.step(i)
        torch.cuda.synchronize()
        mark("clean", step=n, words=cand.errors())
    barrier()
    mark("armed")
    for n in range(2):
        try:
            cand.step(i)
            torch.cuda.synchronize()
            mark("finished", step=n, words=cand.errors())
        except BaseException as e:  # noqa: BLE001 - whatever the runtime raises for a stopped launch
            mark("raised", step=n, error=f"{type(e).__name__}: {str(e)[:300]}")
            os._exit(3)
    mark("ran_on")
    os._exit(0)


def failstop_one(args, out_dir: str) -> None:
    """``--tp 1 --failstop``: the one rank, as a process of its own (a spawned process
    starts from the module's TP)."""
    global TP
    TP = 1
    single_card(args, out_dir)


def failstop(args, init_method: str, out_dir: str) -> int:
    """The launcher of ``--failstop``: the rank processes on their own, judged by how
    and when each one ends."""
    f_rank = int(args.fault.split(":")[0])
    for r in range(TP):
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(out_dir, f"{args.log}.rank{r}.marks"))
    mp = torch.multiprocessing.get_context("spawn")
    if TP == 1:
        procs = [mp.Process(target=failstop_one, args=(args, out_dir))]
    else:
        procs = [
            mp.Process(target=worker, args=(r, init_method, args, out_dir))
            for r in range(TP)
        ]
    for p in procs:
        p.start()
    t0, ended = time.time(), {}
    while len(ended) < TP and time.time() - t0 < args.hard:
        for r, p in enumerate(procs):
            if r not in ended and not p.is_alive():
                ended[r] = time.time()
        time.sleep(0.2)
    hung = [r for r in range(TP) if r not in ended]
    for r in hung:
        procs[r].kill()
    for p in procs:
        p.join(30)
    limit = args.deadline + args.margin
    ok, summary = True, []
    for r, p in enumerate(procs):
        events = []
        with contextlib.suppress(FileNotFoundError):
            with open(os.path.join(out_dir, f"{args.log}.rank{r}.marks")) as f:
                events = [json.loads(line) for line in f if line.strip()]
        armed = next((e["t"] for e in events if e["what"] == "armed"), None)
        finished = [e["step"] for e in events if e["what"] == "finished"]
        raised = next((e for e in events if e["what"] == "raised"), None)
        took = (ended[r] - armed) if (r in ended and armed is not None) else None
        if r in hung:
            how, good = (
                f"STILL RUNNING after {args.hard:.0f} s (killed by the launcher)",
                False,
            )
        elif armed is None:
            how, good = f"ended before the stalled step (exit code {p.exitcode})", False
        elif any(e["what"] == "ran_on" for e in events):
            how, good = (
                f"RAN ON: finished the stalled step and one more, error words {events[-2].get('words')}",
                False,
            )
        else:
            end = (
                f"raised {raised['error']!r} in step {raised['step']}"
                if raised
                else f"ended by signal {-p.exitcode}"
                if (p.exitcode or 0) < 0
                else f"exit code {p.exitcode}"
            )
            allowed = limit * (2 if finished else 1)
            good = took <= allowed and not (r == f_rank and finished)
            how = f"stopped: {end}, {took:.1f} s after the stalled step began (allowed {allowed:.0f} s){'; finished the stalled step first' if finished else ''}"
        ok = ok and good
        summary.append(
            {
                "rank": r,
                "ok": good,
                "how": how,
                "exitcode": p.exitcode,
                "events": events,
            }
        )
        print(
            f"FAILSTOP rank {r}{' (stalled)' if r == f_rank else ''}: {'ok' if good else 'NOT OK'}: {how}",
            flush=True,
        )
    with open(os.path.join(out_dir, f"{args.log}.failstop.json"), "w") as f:
        json.dump(
            {"args": vars(args), "passed": ok, "ranks": summary},
            f,
            indent=1,
            default=str,
        )
    print(
        f"FAILSTOP VERDICT {'PASS' if ok else 'FAIL'}: fault {args.fault}, stop={args.stop}, deadline {args.deadline} s: "
        f"{sum(x['ok'] for x in summary)} of {TP} ranks stopped in time",
        flush=True,
    )
    return 0 if ok else 1


# --------------------------------------------------------------------------- the launcher


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument(
        "--against",
        default="",
        help="a second candidate: the two must return the same bytes on every step",
    )
    ap.add_argument("--widths", default="8,16,24,32")
    ap.add_argument(
        "--single",
        action="store_true",
        help="four threads on one card: ref and neg:<name> only, no graph",
    )
    ap.add_argument(
        "--segment",
        default="ffn",
        choices=("ffn", "layer", "dense", "span", "last", "entry"),
    )
    ap.add_argument(
        "--tp",
        type=int,
        default=4,
        choices=(1, 4),
        help="1: one rank on one card, the candidate built for a single rank (a new key's first run)",
    )
    ap.add_argument(
        "--dense",
        action="store_true",
        help="--segment span: the layer's MLP is the dense one (the target's layers 0 to 2)",
    )
    ap.add_argument(
        "--contexts",
        default="edge,30000",
        help="--segment layer, span: the requests' committed prefixes",
    )
    ap.add_argument(
        "--inputs",
        default="random",
        help="random, or real:<directory of a server's capture> (--segment ffn --weights real --layer N)",
    )
    ap.add_argument(
        "--shared",
        default="input",
        choices=("input", "computed"),
        help="--segment ffn: the shared expert's output is an input, or the half layer computes it (the rank's FP8 MLP)",
    )
    ap.add_argument("--kinds", default="")
    ap.add_argument(
        "--checks",
        default="",
        help="by default compare,twice,rows,graph (--single: no graph; --inputs real:<dir>: compare,twice); special is on request",
    )
    ap.add_argument(
        "--replays",
        type=int,
        default=3,
        choices=(1, 2, 3),
        help="the graph check: a captured graph is replayed on this many steps after the captured one",
    )
    ap.add_argument(
        "--rows-groups",
        default="",
        help="the rows check within groups of widths, e.g. 8,16/24,32: a group's first width against its others (by default the 8-row step against every other; a whole layer, a span and the last layer: 8,16/24,32)",
    )
    ap.add_argument(
        "--specials",
        default="",
        help="with the special check: some of its cases (<tensor>[@rank]:<what>), comma separated",
    )
    ap.add_argument("--weights", default="random", choices=("random", "real"))
    ap.add_argument("--layer", default="5")
    ap.add_argument(
        "--criterion",
        default="bytes",
        help="the routed experts: SGLang's bytes, or exact:<slack> for a stage that only reorders SGLang's sums (its error against the exact sum at most SGLang's times the slack)",
    )
    ap.add_argument(
        "--logits",
        default="bytes",
        choices=("within", "bytes"),
        help="the router's scores: SGLang's bytes (and then SGLang's experts, row for row), or within the roundings of the exact sum",
    )
    ap.add_argument(
        "--attn",
        default="bytes",
        choices=("exact", "bytes"),
        help="--segment layer: the attention output held to SGLang's bytes, or to the exact attention (a core with a split of its own)",
    )
    ap.add_argument(
        "--pool",
        type=int,
        default=0,
        help="random weights: the router's correction bias favours this many experts, so every row picks its 4 among them (experts with many rows of a step: 4 puts every row on the same 4)",
    )
    ap.add_argument(
        "--ties",
        action="store_true",
        help="random weights: router scores tie inside every row's top 4 and across their end (experts that hold one router row and one correction bias)",
    )
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--seeds",
        type=int,
        default=1,
        help=f"--segment ffn: inputs of this many seeds a width and kind (compare); {GATE_SEEDS} or more: the routed experts by their statistics",
    )
    ap.add_argument(
        "--stat",
        default="",
        help="a gate run's bounds, e.g. median=1.0001,max=1.005,share=0.03,row=1.05,balance=2",
    )
    ap.add_argument("--expect-reject", default="")
    ap.add_argument(
        "--lag",
        default="",
        help="MODE or MODE:POINT, --segment span: the MoE layer's ONE launch built "
        "with a wave that reads late (1), and without the barrier after that read "
        "(2: with --expect-reject), at every point or at POINT alone",
    )
    ap.add_argument("--fault", default="")
    ap.add_argument("--deadline", type=float, default=60.0)
    ap.add_argument("--margin", type=float, default=15.0)
    ap.add_argument(
        "--stop",
        type=int,
        default=0,
        help="with --fault: 1 builds the served launches, whose failed wait faults",
    )
    ap.add_argument(
        "--failstop",
        action="store_true",
        help="with --fault: judge by how the rank processes end",
    )
    ap.add_argument(
        "--hard",
        type=float,
        default=600.0,
        help="--failstop: kill the rank processes after this many seconds",
    )
    ap.add_argument("--log", default="four")
    ap.add_argument(
        "--out",
        default="",
        help="a directory for the ranks' logs and records (default: a temporary "
        "one, removed when the run ends)",
    )
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args(argv)
    args.stat_text = args.stat
    if not args.checks:  # what a run of this kind can make
        if args.inputs.startswith("real:"):  # a capture's steps: no request alone
            args.checks = "compare,twice"
        elif args.single:  # four threads on one card: no graph of their ring
            args.checks = "compare,twice,rows"
        else:
            args.checks = "compare,twice,rows,graph"
    if args.tp == 1:
        global TP
        TP = 1  # one rank, in this process (the ring of one)
        if (
            (args.kinds and args.kinds != "randn")
            or (
                args.candidate.startswith("neg:")
                and args.candidate[4:] not in TP1_NEGATIVES
            )
            or args.inputs != "random"
            or args.single
        ):
            raise SystemExit(
                f"--tp 1: randn inputs, ref, a candidate or neg:<one of {', '.join(TP1_NEGATIVES)}>, "
                "no capture (and no --single: it is one rank already)"
            )
        if args.failstop and args.fault and args.fault.split(":")[0] != "0":
            raise SystemExit(
                "--tp 1 --failstop: the one rank is rank 0 (--fault 0:SITE:AFTER)"
            )
        args.kinds = "randn"
    if not args.kinds:
        args.kinds = (
            "randn"
            if args.weights == "real"
            or args.segment in ("layer", "span", "last", "entry")
            else ",".join(KINDS)
        )
    args.max_position = (
        max(max(K.prefixes_of(c)) for c in args.contexts.split(",")) + 64
    )
    bad = [c for c in args.checks.split(",") if c not in CHECKS] + [
        k for k in args.kinds.split(",") if k not in KINDS
    ]
    bad += [
        v for v in args.widths.split(",") if int(v) % REQ or not 1 <= int(v) // REQ <= 4
    ]
    if bad or not (args.criterion.startswith("exact") or args.criterion == "bytes"):
        raise SystemExit(
            f"unknown {bad}: checks {CHECKS}, kinds {KINDS}, widths 8, 16, 24, 32, criterion exact[:slack] or bytes"
        )
    if (
        args.fault
        and args.candidate in ("ref",)
        or args.fault
        and args.candidate.startswith("neg:")
    ):
        raise SystemExit("--fault needs a candidate with a guard")
    if (args.failstop or args.stop) and not args.fault:
        raise SystemExit("--failstop and --stop go with --fault")
    lags = [mode + point for mode in "12" for point in ("", ":1", ":2", ":3", ":4")]
    if args.lag and (
        args.lag not in lags
        or args.segment != "span"
        or args.dense
        or args.fault
        or (args.lag[0] == "2" and not args.expect_reject)
    ):
        raise SystemExit(
            "--lag MODE[:POINT]: 1 or 2 and a point 1 .. 4, --segment span (a MoE "
            "layer's, not --dense), without --fault; 2 with --expect-reject"
        )
    if args.inputs.startswith("real:") and args.segment == "layer":
        if (
            args.weights != "real"
            or args.fault
            or set(args.checks.split(",")) - {"compare", "twice"}
        ):
            raise SystemExit(
                "--segment layer --inputs real:<dir> goes with --weights real --layer N and --checks compare,twice"
            )
        by_rows = real_layer_steps(args.inputs[5:], int(args.layer))
        lacking = [v for v in args.widths.split(",") if int(v) not in by_rows]
        if lacking:
            raise SystemExit(
                f"--inputs {args.inputs}: layer {args.layer} holds the requests' context at widths {sorted(by_rows)}; not at {lacking}"
            )
    elif args.inputs.startswith("real:"):
        if args.weights != "real" or args.fault or "special" in args.checks.split(","):
            raise SystemExit(
                "--inputs real:<dir> goes with --weights real --layer N, without --fault and special"
            )
        steps = real_steps(args.inputs[5:], int(args.layer))
        have = sorted(
            {
                rows
                for by_rows in steps.values()
                for rows, ranks in by_rows.items()
                if len(ranks) == TP
            }
        )
        lacking = [
            v
            for v in args.widths.split(",")
            if any(
                int(v) not in by_rows or len(by_rows[int(v)]) != TP
                for by_rows in steps.values()
            )
        ]
        if not steps or lacking:
            raise SystemExit(
                f"--inputs {args.inputs}: layer {args.layer} has steps {sorted(steps)} with the four ranks at widths {have}; not at {lacking}"
            )
    elif args.inputs != "random":
        raise SystemExit("--inputs: random or real:<directory>")
    if args.segment == "dense" and (
        args.inputs != "random" or args.failstop or args.seeds != 1
    ):
        raise SystemExit(
            "--segment dense: random inputs (no capture holds a dense layer's), one seed, no --failstop"
        )
    if args.segment == "layer" and args.failstop:
        raise SystemExit(
            "--segment layer: no --failstop (its launches are the served ones, each "
            "a launch of its own: --segment ffn, span, last or entry)"
        )
    if args.dense and args.segment != "span":
        raise SystemExit("--dense goes with --segment span (or: --segment dense)")
    if args.segment == "span":
        if args.inputs != "random":
            raise SystemExit("--segment span: random inputs")
        lo, hi = (0, 2) if args.dense else (3, 58)
        if args.weights == "real" and not (
            args.layer.isdigit() and lo <= int(args.layer) <= hi
        ):
            raise SystemExit(
                f"--segment span{' --dense' if args.dense else ''} --layer N: a target layer {lo} .. {hi} (one with a layer after it)"
            )
        if not args.rows_groups:
            args.rows_groups = (
                "8,16/24,32"  # the core follows SGLang's split of a width
            )
    if args.segment == "last":
        if args.inputs != "random":
            raise SystemExit("--segment last: random inputs")
        if args.weights == "real" and args.layer != str(S.TARGET_LAYERS - 1):
            raise SystemExit(
                f"--segment last --layer N: the target's last layer, {S.TARGET_LAYERS - 1}"
            )
        if not args.rows_groups:
            args.rows_groups = (
                "8,16/24,32"  # the core follows SGLang's split of a width
            )
    if args.segment == "layer" and not args.rows_groups:
        args.rows_groups = "8,16/24,32"  # SGLang's own attention: its split of a width
    if args.pool and (
        args.weights != "random"
        or args.segment in ("dense", "entry")
        or args.dense
        or not 4 <= args.pool <= S.EXPERTS
    ):
        raise SystemExit(
            f"--pool: 4 .. {S.EXPERTS} experts, random weights, a MoE half layer (not --segment dense, entry or --dense)"
        )
    if args.ties and (
        args.weights != "random"
        or args.segment in ("dense", "entry")
        or args.dense
        or args.pool
    ):
        raise SystemExit(
            "--ties: random weights, a MoE half layer (not --segment dense, entry or --dense), without --pool"
        )
    if args.segment == "entry":
        if args.inputs != "random":
            raise SystemExit("--segment entry: random inputs")
        if args.weights == "real" and args.tp == 1:
            raise SystemExit(
                "--segment entry --weights real: four ranks (a rank's shard of the "
                "checkpoint's vocabulary; one rank would hold all of it)"
            )
    if "special" in args.checks.split(","):
        if args.segment in ("layer", "entry"):
            raise SystemExit(f"the special check is not --segment {args.segment}'s")
        specials(args)  # refuses an unknown name here, before the ranks start
    if args.stop and not args.failstop:
        raise SystemExit(
            "--stop 1 stops the rank processes: judge them with --failstop"
        )
    # the rows check: every width's group, by its first width
    groups = [
        [int(v) for v in g.split(",")]
        for g in (args.rows_groups or "8,16,24,32").split("/")
    ]
    listed = [w for g in groups for w in g]
    if sorted(listed) != [8, 16, 24, 32]:
        raise SystemExit(
            f"--rows-groups {args.rows_groups}: every width once, e.g. 8,16/24,32"
        )
    args.rows_head = {w: g[0] for g in groups for w in g}
    args.kind_now = ""
    args.stat = dict(STAT)
    for item in filter(None, args.stat_text.split(",")):
        name, _, value = item.partition("=")
        if name not in STAT:
            raise SystemExit(f"--stat {item}: {sorted(STAT)}")
        args.stat[name] = float(value)
    if args.seeds < 1 or (args.seeds > 1 and args.segment != "ffn"):
        raise SystemExit("--seeds: 1 or more, --segment ffn")
    if args.against and (args.fault or args.failstop):
        raise SystemExit("--against goes with the checks, not with --fault")
    if args.single and (
        not (args.candidate == "ref" or args.candidate.startswith("neg:"))
        or not (
            not args.against or args.against == "ref" or args.against.startswith("neg:")
        )
        or "graph" in args.checks
        or args.fault
    ):
        raise SystemExit(
            "--single takes ref or neg:<name>, without graph and without --fault"
        )
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    out_dir = args.out
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    else:
        # the ranks' logs and records: this run's own directory, gone with the run
        out_dir = tempfile.mkdtemp(prefix="gfx942_four_")
        atexit.register(shutil.rmtree, out_dir, ignore_errors=True)
    for r in range(TP):
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(out_dir, f"{args.log}.rank{r}.json"))
    init_method = get_distributed_init_method(get_ip(), args.port or get_open_port())
    print(
        f"FOUR segment={args.segment}{' --dense' if args.dense else ''} candidate={args.candidate} widths={args.widths} {'contexts=' + args.contexts if args.segment in ('layer', 'span', 'last', 'entry') else 'kinds=' + args.kinds} checks={args.checks} weights={args.weights}{' inputs=' + args.inputs if args.inputs != 'random' else ''}"
        f"{' layer ' + str(args.layer) if args.weights == 'real' else ''} criterion={args.criterion} logits={args.logits} attn={args.attn} fault={args.fault or '-'}"
        f"{' stop=' + str(args.stop) + ' failstop' if args.failstop else ''}"
        f"{' lag=' + args.lag if args.lag else ''}",
        flush=True,
    )
    if args.failstop:
        return failstop(args, init_method, out_dir)
    if args.single or args.tp == 1:
        single_card(args, out_dir)
    else:
        torch.multiprocessing.spawn(
            worker, args=(init_method, args, out_dir), nprocs=TP, join=True
        )
    ranks = []
    for r in range(TP):
        with open(os.path.join(out_dir, f"{args.log}.rank{r}.json")) as f:
            ranks.append(json.load(f))
    total = sum(len(x["records"]) for x in ranks)
    failed = [
        (x["rank"], rec)
        for x in ranks
        for rec in x["records"]
        if rec["status"] != "PASS"
    ]
    missing = sum(len(x["missing"]) for x in ranks)
    for x in ranks:
        bad_n = sum(rec["status"] != "PASS" for rec in x["records"])
        print(
            f"FOUR rank {x['rank']}: {len(x['records']) - bad_n} passed, {bad_n} failed, {len(x['missing'])} missing",
            flush=True,
        )
    for r, rec in failed[:24]:
        print(
            f"FOUR FAILED rank {r} {rec['key']} [{rec['kind']}] {rec['detail']}",
            flush=True,
        )
    st = ranks[0].get("experts") or {}
    if st.get("rows"):
        gaps = sorted(o["gap"] for o in st["other"])
        print(
            f"FOUR experts identical to SGLang's (rank 0, {st['rows']} rows of the compared steps): ids in SGLang's order {st['in_order']}, as a set {st['as_a_set']}, "
            f"ids and weights' bytes {st['with_weights']}; rows with another expert {len(gaps)}"
            + (
                f", SGLang's gap between its 4th and 5th score there {gaps[0]:.2e} .. {gaps[-1]:.2e}"
                if gaps
                else ""
            ),
            flush=True,
        )
    spent = {who: sorted(v) for who, v in (st.get("step_ms") or {}).items() if v}
    if spent:
        print(
            "FOUR NOTE steps (rank 0, eager, wall time from an idle card to an idle card): "
            + "; ".join(
                f"{who} {len(v)} steps, median {v[len(v) // 2]:.1f} ms, largest {v[-1]:.1f} ms"
                for who, v in spent.items()
            ),
            flush=True,
        )
    hist = st.get("slot_rows") or {}
    if hist:
        print(
            "FOUR slots (rank 0, SGLang's picks of the compared steps): experts by the rows of a step routed to them: "
            + ", ".join(
                f"{c} rows: {hist[str(c)]}" for c in sorted(int(k) for k in hist)
            ),
            flush=True,
        )
    stat_ok = True
    pooled = sorted(
        v for x in ranks for v in (x.get("experts") or {}).get("ratios", [])
    )
    if pooled:
        limit = float(args.criterion.partition(":")[2] or 1.0)
        n, med, top = len(pooled), pooled[len(pooled) // 2], pooled[-1]
        over = sum(v > limit for v in pooled)
        rows_all = sorted(
            v for x in ranks for v in (x.get("experts") or {}).get("row_ratios", [])
        )
        nr = max(len(rows_all), 1)
        by_rows = (
            (
                f"; by row ({len(rows_all)} rows): median {rows_all[len(rows_all) // 2]:.6f}, largest {rows_all[-1]:.6f}, above {limit:g}: {sum(v > limit for v in rows_all) / nr:.2%}, "
                f"above 1.005: {sum(v > 1.005 for v in rows_all) / nr:.2%}"
            )
            if rows_all
            else ""
        )
        line = (
            f"routed experts over {n} steps of {TP} ranks ({args.seeds} seed(s)), candidate's error / SGLang's against the exact value: median {med:.6f}, largest {top:.6f}, "
            f"above {limit:g}: {over} ({over / n:.1%}){by_rows}"
        )
        if args.seeds >= GATE_SEEDS:
            st = args.stat
            row_top = rows_all[-1] if rows_all else 0.0
            worse, better = (
                sum(v > limit for v in rows_all),
                sum(v < 2 - limit for v in rows_all),
            )
            stat_ok = (
                med <= st["median"]
                and top <= st["max"]
                and over / n <= st["share"]
                and row_top <= st["row"]
                and worse <= st["balance"] * max(better, 1)
            )
            print(
                f"FOUR STAT {'PASS' if stat_ok else 'FAIL'} {line}; rows above {limit:g}: {worse}, below {2 - limit:g}: {better} "
                f"(need median <= {st['median']:g}, largest <= {st['max']:g}, share above {limit:g} <= {st['share']:.0%}, "
                f"largest row <= {st['row']:g}, rows above <= {st['balance']:g} x rows below)",
                flush=True,
            )
        else:
            print(
                f"FOUR NOTE {line} (not a gate run: fewer than {GATE_SEEDS} seeds, every step is held to {limit:g})",
                flush=True,
            )
    if (
        args.expect_reject == "STAT"
    ):  # every record passes and the run's statistics do not
        ok = (
            bool(pooled)
            and args.seeds >= GATE_SEEDS
            and not stat_ok
            and not failed
            and not missing
        )
        print(
            f"FOUR VERDICT {'PASS' if ok else 'FAIL'} (expected a rejection by the run's statistics alone): FOUR STAT {'FAIL' if not stat_ok else 'PASS'}, "
            f"{len(failed)} record(s) failed; {total} records on {TP} ranks",
            flush=True,
        )
    elif args.expect_reject:
        caught = [
            rec
            for _, rec in failed
            if rec["kind"] in ("content", "claim") and args.expect_reject in rec["key"]
        ]
        # (a rejection is of what the run names: a record of the fence's own that
        # fails and is not the one expected breaks the run as a shape does)
        broken = [
            rec
            for _, rec in failed
            if rec["kind"] not in ("content", "claim")
            or (
                rec["key"].startswith("guard.") and args.expect_reject not in rec["key"]
            )
        ]
        ok = bool(caught) and not broken
        print(
            f"FOUR VERDICT {'PASS' if ok else 'FAIL'} (expected a rejection by {args.expect_reject!r}): {len(caught)} such record(s) failed on content, "
            f"{len(broken)} on a shape, an exception or the fence's own records; {total} records on {TP} ranks",
            flush=True,
        )
    else:
        ok = (
            total > 0
            and not failed
            and not missing
            and all(x["passed"] for x in ranks)
            and stat_ok
        )
        print(
            f"FOUR VERDICT {'PASS' if ok else 'FAIL'} {args.candidate}: {total - len(failed)} passed, {len(failed)} failed, {missing} missing on {TP} ranks",
            flush=True,
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
