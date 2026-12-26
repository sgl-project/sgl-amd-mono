# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3 gfx942 (MI300X) layer launch on random weights in SGLang's layouts,
under torchrun at TP8 (``glm53_gfx942/check_layer.py`` and the scripts beside it), at
the widths the spec builds there, 2, 4, 8, 12 and 16 rows. As
``test_glm53_kernels.py`` checks gfx950's: each launch kind finishes on every rank
with no error word and the same output, on the bf16 and the FP8 MLA cache, and writes
exactly its live rows' cache rows (none of a pad row's), also with the pad row's input
zeros, as a served step has it; each 4 rows of an 8-, a 12- and a 16-row step equal a
4-row launch on them (one request a row, also beside pad rows, and 2, 3 and 4 requests'
verify rows; the MoE layers and the dense ones), a 12-row step of 2 requests of 6 verify
rows the 8-row launch of each, and an 8-row step lists every row's keys as its
4-row launch lists them where the level the top-k select stops at orders the list (a
2-row launch's select holds fewer candidates, and a 4-row step parts from 2-row
launches on exactly the rows between the two); a graph of the model order's first
launches, and of layer 0, the dense layers, the first MoE layers and the tail, replays
the eager step bitwise, for one request a row, for verify rows and beside a pad row
fed zeros; every selected token of a row past 2048 keys is a pair tagged with its
indexer launch's tag that holds the slot the launch publishes; a dense layer's MLP and
the tail's logits are within the spec's bounds against f32 references, and fail them
with a scale or the final norm off; layer 0 from the token ids, which the build uses
where the launch can read SGLang's embedding rows in place, equals the dense launch
fed the gathered
embedding rows, which it uses elsewhere; and every indexer row's list is the exact
top-k of the launch's scores in the selection's order (``check_topk.py``), on random,
tied, zero and recency-heavy index caches, at about 8K and 300K keys (and for layer 0
and a dense layer at 8K and 128K).

What gfx942 alone has: a MoE launch's attention and MLP against f32 references, within
the spec's bounds (``--check-attn``, ``--check-moe``: the FP8 arithmetic there is not
gfx950's); the index keys a launch caches against SGLang's writer of that cache on
gfx942, byte for byte and scale for scale (``check_index_key.py``); a row of more than
64 x 8,192 keys, which selects on more than 64 slices (74 and 128 here); cached
index keys that hold FNUZ's NaN byte, which score 0; a MoE launch's routing with
selection biases of a checkpoint's size, where its experts are the top eight of its
own scores plus the f32 bias, and where handed the biases rounded to bf16 it follows
those, which are other experts (``--check-route``); and a step past 8 rows on index
scores a part in a thousand apart, where the level a row's top-k select stops at
orders its list: the rows equal 4-row launches on them there too, a row with a few
keys more in the select's first bucket than a 4-row launch's select holds among them
(``--close-scores``).

Needs gfx942 GPUs, and runs on 8 of them: TP8, as served. On a host with 2 to 7 it
runs on 4 or 2, each rank holding a TP8 shard (``--shard-tp 8``): the launches are the
TP8 ones, and the TP sums run over the ranks there are, so that is a check of the
code, not of TP8. The CI's nodes are gfx950, where every test here is skipped; run
them by hand on MI300X and attach the result to the PR:

    HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 python3 -m pytest -v \\
        test/kernels/test_glm53_gfx942_kernels.py test/kernels/test_glm53_gfx942_isa.py \\
        test/kernels/test_common_gfx942.py test/kernels/test_glm53_gfx942_compile.py

(the three other files: one GPU for the helpers a launch is made of, and none for the
compile of every launch).
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

from sgl_amd_mono.glm53.gfx942 import admission


def _gfx942_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx942" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


SCRIPTS = Path(__file__).with_name("glm53_gfx942")
CHECK = SCRIPTS / "check_layer.py"
TOPK = SCRIPTS / "check_topk.py"
KEY = SCRIPTS / "check_index_key.py"
# the TP size the spec serves on gfx942, and the widths it builds there
(TP,) = admission.TP_SIZES
WIDTHS = ",".join(map(str, admission.WIDTHS))
# the ranks a check runs on: the TP size's, or on a host with fewer GPUs the 4 or 2 it
# has, each holding a shard of the TP size
RANKS = next((n for n in (TP, 4, 2) if n <= _gfx942_gpus()), 0)
MLA_CACHES = ("bf16", "fp8")
# With --close-scores a row's position is the count of its cached keys, which the first
# bucket of its top-k select holds (but for a row whose scores cross a bucket's
# boundary: the check needs rows near the select's room on each side, not every row).
# Rows a key apart around the 4,096 candidates the select of a launch of 4 rows or
# more holds, then up to the candidates an 8-row launch's own X region would hold
# (4,533 with the MoE, 4,405 with a dense MLP) and one past them
CLOSE_POSITIONS = {
    "index": "4095,4096,4097,4098,4104,4352,4533,4534",
    "dense": "4095,4096,4097,4098,4104,4352,4405,4406",
}
# and around the 3,856 a 2-row launch's select holds
CLOSE_POSITIONS_2 = "3855,3856,3857,3858"
# With verify rows (``--rowsets v4``) a position is a request's first: the buckets of
# its four rows hold the cached keys before it and whichever of the step's own keys up
# to theirs score among them. The first request's rows hold no more than the 4,096
# whichever do, the second's more
CLOSE_VERIFY_POSITIONS = "4092,4097"
# the rows of a step past 8 rows: around the 4,096, then up to some hundreds past it
CLOSE_POSITIONS_WIDE = (
    "4095,4096,4097,4098,4100,4104,4112,4128,4160,4192,4193,4194,4224,4352,4533,4534"
)


@unittest.skipIf(RANKS < 2, "needs gfx942 GPUs: 8 for TP8, at least 2")
class TestMonoGlm53Gfx942Kernels(CustomTestCase):
    def _check(self, *args: str, script: Path = CHECK, rows: str = WIDTHS) -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={RANKS}",
            f"--master-port={29640 + RANKS}",
            str(script),
            "--rows",
            rows,
            *args,
        ]
        if RANKS != TP:
            cmd += ["--shard-tp", str(TP)]
        result = subprocess.run(
            cmd,
            env={**os.environ, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"},
            timeout=3600,
        )
        self.assertEqual(
            result.returncode, 0, f"{script.name} {' '.join(args)} on {RANKS} ranks"
        )

    def test_each_launch_kind_writes_its_rows(self):
        # the last row a pad row
        for kind in ("shared", "index", "dense", "embed"):
            for kv in MLA_CACHES:
                with self.subTest(kind=kind, kv=kv):
                    self._check(
                        "--kind", kind, "--kv", kv, "--rowsets", "p1", "--writes"
                    )
        # the pad row's input zeros, as the forward hands it: at 2 rows such a row
        # loads none of its routed experts' weights
        for kind in ("shared", "index"):
            with self.subTest(kind=kind, pads="zeros"):
                self._check(
                    "--kind",
                    kind,
                    "--kv",
                    "fp8",
                    "--rowsets",
                    "p1",
                    "--writes",
                    "--zero-pads",
                )

    def test_graph_replays_equal_the_eager_step(self):
        # 3 shared launches, an indexer launch, 3 shared, an indexer launch. 200
        # replays: a hand-off that is a barrier short shows in one of a few hundred
        for kv in MLA_CACHES:
            with self.subTest(kv=kv):
                self._check(
                    "--kind",
                    "model",
                    "--launches",
                    "8",
                    "--replays",
                    "200",
                    "--rowsets",
                    "p0,v4",
                    "--kv",
                    kv,
                )
        # the last row a pad row fed zeros
        self._check(
            "--kind",
            "model",
            "--launches",
            "8",
            "--replays",
            "200",
            "--rowsets",
            "p1",
            "--kv",
            "fp8",
            "--zero-pads",
        )

    def test_graph_replays_with_the_dense_layers_and_the_tail(self):
        # layer 0 from the tokens, 2 dense launches, 3 shared, an indexer launch and
        # the tail
        for kv in MLA_CACHES:
            with self.subTest(kv=kv):
                self._check(
                    "--kind",
                    "full",
                    "--launches",
                    "7",
                    "--replays",
                    "200",
                    "--rowsets",
                    "p1,v4",
                    "--kv",
                    kv,
                )

    def test_a_wide_step_s_rows_equal_4_row_launches_on_them(self):
        # each run of 4 rows of the 8-, the 12- and the 16-row step against a 4-row
        # launch on them, bitwise: one request a row, the same with the last row and
        # with the last three rows pad rows (a decode step of 9 or of 13 requests has
        # three), and 4 verify rows a request. Above 8 rows the MoE's up/gate tiles
        # run on a pair of workgroups and its down keeps its products in memory: a
        # row's sums are those of the 4-row launch. A dense layer's MLP takes the same
        # tiles there, an expert-shaped slice for an expert
        for kind, launches in (("model", "4"), ("dense", "3")):
            for kv in MLA_CACHES:
                with self.subTest(kind=kind, kv=kv):
                    self._check(
                        "--kind",
                        kind,
                        "--launches",
                        launches,
                        "--rowsets",
                        "p0,p1,p3,v4",
                        "--kv",
                        kv,
                        "--split-check",
                        "4",
                        rows="8,12,16",
                    )

    def test_two_requests_of_6_verify_rows_equal_an_8_row_launch_of_each(self):
        # the 12-row step of 2 requests' 6 verify rows against the launch the forward
        # runs one such request on, its 6 rows and 2 pad rows fed zeros at 8 rows,
        # bitwise: a request's rows end inside one of the 12-row launch's runs of 4
        for kv in MLA_CACHES:
            with self.subTest(kv=kv):
                self._check(
                    "--kind",
                    "model",
                    "--launches",
                    "4",
                    "--rowsets",
                    "v6",
                    "--kv",
                    kv,
                    "--split-check",
                    "6",
                    rows="12",
                )

    def test_an_8_row_step_selects_at_the_level_of_a_4_row_launch(self):
        # the level a row's top-k select stops at orders its list, and an 8-row launch
        # stops where a 4-row launch does, whatever candidates its own X region would
        # hold. Every cached key scores within a part in a thousand of the others, so
        # the select's first bucket holds a row's cached keys (those on one side of a
        # bucket's boundary where a row's scores cross one): every row's list is its
        # 4-row launch's entry for entry, and its update bitwise. One request a row,
        # and the step as served: two requests' verify rows
        for kind, positions in CLOSE_POSITIONS.items():
            for rowset, at in (("p0", positions), ("v4", CLOSE_VERIFY_POSITIONS)):
                with self.subTest(kind=kind, rowset=rowset):
                    self._check(
                        "--kind",
                        kind,
                        "--launches",
                        "1",
                        "--steps",
                        "1",
                        "--kv",
                        "fp8",
                        "--rowsets",
                        rowset,
                        "--positions",
                        at,
                        "--close-scores",
                        "--split-check",
                        "4",
                        rows="8",
                    )

    def test_a_4_row_step_parts_from_2_row_launches_past_their_select_s_room(self):
        # the control of the test above: a 2-row launch's select holds fewer
        # candidates (its X region is smaller), so a row whose first bucket holds
        # more than its 3,856 and no more than the 4,096 of a 4-row launch is listed
        # at another level by the two. The same comparison finds another order on
        # exactly those rows, and the other rows' lists and updates the same
        self._check(
            "--kind",
            "index",
            "--launches",
            "1",
            "--steps",
            "1",
            "--kv",
            "fp8",
            "--rowsets",
            "p0",
            "--positions",
            CLOSE_POSITIONS_2,
            "--close-scores",
            "--split-check",
            "2",
            rows="4",
        )

    def test_a_step_past_8_rows_selects_at_the_level_of_a_4_row_launch(self):
        # past 8 rows a launch stops where a 4-row launch does too (16 rows: the
        # widest launch, and its region would hold more): the rows' first buckets
        # hold a few fewer and a few more than a 4-row launch's select holds, and
        # every row's list is its 4-row launch's entry for entry
        self._check(
            "--kind",
            "index",
            "--launches",
            "1",
            "--steps",
            "1",
            "--kv",
            "fp8",
            "--rowsets",
            "p0",
            "--positions",
            CLOSE_POSITIONS_WIDE,
            "--close-scores",
            "--split-check",
            "4",
            rows="12,16",
        )

    def test_dense_mlp_within_its_bounds(self):
        for kv in MLA_CACHES:
            with self.subTest(kv=kv):
                self._check(
                    "--kind", "dense", "--kv", kv, "--rowsets", "p0,p1", "--check-dense"
                )

    def test_moe_mlp_within_its_bounds(self):
        for kv in MLA_CACHES:
            with self.subTest(kv=kv):
                self._check(
                    "--kind", "shared", "--kv", kv, "--rowsets", "p0,p1", "--check-moe"
                )
        # the live rows' MLP beside a pad row fed zeros
        self._check(
            "--kind",
            "shared",
            "--kv",
            "fp8",
            "--rowsets",
            "p1",
            "--check-moe",
            "--zero-pads",
        )

    def test_moe_routes_on_the_f32_selection_bias(self):
        self._check(
            "--kind", "shared", "--kv", "fp8", "--rowsets", "p0,p1", "--check-route"
        )

    def test_attention_within_its_bounds(self):
        for kv in MLA_CACHES:
            with self.subTest(kv=kv):
                self._check(
                    "--kind",
                    "shared",
                    "--launches",
                    "1",
                    "--kv",
                    kv,
                    "--rowsets",
                    "p0,p1",
                    "--check-attn",
                )

    def test_layer_0_from_the_tokens_equals_the_dense_launch(self):
        for kv in MLA_CACHES:
            with self.subTest(kv=kv):
                self._check(
                    "--kind",
                    "embed",
                    "--launches",
                    "1",
                    "--kv",
                    kv,
                    "--rowsets",
                    "p0,p1",
                    "--check-embed",
                )

    def test_tail_logits_within_their_bounds(self):
        self._check("--kind", "head", "--launches", "0", "--check-head")

    def test_selected_tokens_carry_the_launch_tag(self):
        self._check("--kind", "index", "--check-tags", "--rowsets", "p0,v4")

    def test_index_keys_are_cached_as_sglangs_writer_caches_them(self):
        for kind in ("index", "dense", "embed"):
            with self.subTest(kind=kind):
                self._check("--kind", kind, "--rowsets", "p0,v4", script=KEY)

    def test_indexer_selects_the_exact_top_k(self):
        # the caches of the default set, the one with FNUZ's NaN byte among them
        self._check("--pos", "8447,300000", script=TOPK)
        # layer 0 from the tokens and a dense layer: the same indexer stages
        self._check("--kind", "embed", "--pos", "8447,131071", script=TOPK)
        self._check(
            "--kind",
            "dense",
            "--pos",
            "8447,131071",
            "--caches",
            "random,ties",
            script=TOPK,
        )

    def test_a_row_past_64_slices_selects_the_exact_top_k(self):
        # 74 and 128 slices a row: at 2 rows the rows' slices interleave, at 4, 8, 12
        # and 16 each row takes a run of 128 tasks over two, four, six and eight rounds
        # of the grid
        self._check("--pos", "600000,1048000", "--caches", "random,ties", script=TOPK)


if __name__ == "__main__":
    unittest.main()
