# SPDX-License-Identifier: Apache-2.0
"""The gfx1250 step kernel serving SGLang's DSpark decode rounds of 1 .. N requests
(``--enable-amd-monokernel`` without ``SGLANG_AMD_MONO_CHECK``).

SGLang's DSpark worker asks ``Gfx1250DSparkRuntime.decode_round`` to run each decode
round (``bind_dspark_runtime``). A round of one request with static 6-row verify and
sampling the kernel holds (temperature, top-p) is the kernel's (several requests: below):

1. SGLang allocates the verify window as in its own round (``alloc_verify_window``):
   the 6 rows' positions and KV locations.
2. The step's page tables (the target's full and SWA pools, the draft's SWA pool) are
   filled from ``req_to_token`` and the step's locations.
3. The drafts: when the kernel served the request's previous round, its held draft
   launch runs now (it writes its block rows' draft KV at this round's positions, mapped
   in step 2) and its drafts are verified; otherwise SGLang's DSpark proposal draws them.
4. The preparation and target launches (one CUDA graph): Engram, 40 layers, head,
   sampling, verification and the accepted rows' draft context KV, into SGLang's caches.
5. The round's result is built from the kernel's tokens and verdict; SGLang's Engram
   history is updated as its own round does. The draft launch is held for the next
   round, so SGLang's copy of this round's tokens does not queue behind it.

At TP8 (``EARLY_DRAFT``), a round whose next round's rows SGLang has already allocated
ends with ``_round_glue`` instead: one launch writes the round's results and also the
next round's page tables, positions, first verify id and Engram lookback. The draft
launch then follows at once, and the next round skips steps 1-3. The test hook
``EARLY_CHECK`` (tests only) also checks each such round against steps 1-3
(with host syncs; for tests only).

A round of 2 .. ``config.MAX_REQUESTS`` requests (``_round_multi``) does steps 1-5 for the
whole batch, 6 rows a request in batch order, without the early draft launch. The held
draft launch serves the next round only when that round has the same requests in the same
order; otherwise (one joined or left) ``prime_draft`` draws every request's drafts again,
from the draft context each request's last target launch or prefill left in SGLang's pool.

Any other round returns None and SGLang's round runs on the same caches; the next
round the kernel serves takes its drafts from SGLang's proposal.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from .config import MAX_REQUESTS, ROWS_PER_REQ
from .inputs import (
    FILL_BLOCK,
    StepPages,
    _page_of,
    step_refusal,
)
from .kernels import dims as D
from .weights import MonoUnsupported

logger = logging.getLogger(__name__)

ROWS = ROWS_PER_REQ
TOP_K_ALL = 1 << 30  # SGLang's top_k of a request that does not truncate by top-k
STATS_ROUNDS = 1024  # rounds a log line of served and declined counts

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/kernel_plugins/nvidia/dspark_runtime_binding.py": (
        '"device"',
        '"verify_num_draft_tokens"',
        '"target_model_runner"',
        '"draft_model_runner"',
        '"proposer"',
        '"draft_context"',
        '"block_pos_offsets"',
        '"prepare_inputs_once"',
        "pull",
    ),
    "srt/speculative/dspark_components/dspark_planner.py": (
        "alloc_verify_window",
        "positions_2d",
        "verify_cache_loc",
    ),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "make_next_draft_input",
        "draft_block_ids_view",
        "propose",
    ),
    "srt/managers/utils.py": ("GenerationBatchResult",),
    "srt/managers/req.py": (
        "kv",
        "req_pool_idx",
        "kv_committed_len",
        "kv_allocated_len",
        "cache_protected_len",
    ),
    "srt/layers/logits_processor.py": ("LogitsProcessorOutput",),
    "srt/managers/schedule_batch.py": (
        "reqs",
        "seq_lens",
        "seq_lens_cpu",
        "req_pool_indices",
        "out_cache_loc",
        "spec_info",
        "sampling_info",
        "return_logprob",
        "req_to_token_pool",
    ),
    "srt/sampling/sampling_batch_info.py": ("facts", "edits_logits", "seeded"),
    "srt/sampling/sampling_params.py": ("temperature", "top_p", "top_k", "min_p"),
    "srt/mem_cache/deepseek_v4_memory_pool.py": ("full_to_swa_index_mapping",),
    "srt/mem_cache/kv/alloc/runner_ids.py": ("is_translating",),
    "srt/model_executor/model_runner_components/ngram_embedding_manager.py": (
        "update_after_verify",
    ),
    "srt/layers/engram.py": ("history", "commit_after_verify"),
    "srt/managers/overlap_utils.py": (
        "_offered_relay",
        "adopted",
        "published_seq_lens",
        "published_bonus",
        "published_fresh",
        "output_tokens",
    ),
}


class Gfx1250DSparkRuntime:
    """SGLang's ``DSparkRuntime`` over the gfx1250 step kernel (one TP rank)."""

    bindings = frozenset(
        {
            "device",
            "verify_num_draft_tokens",
            "target_model_runner",
            "draft_model_runner",
            "proposer",
            "draft_context",
            "block_pos_offsets",
            "prepare_inputs_once",
        }
    )
    target_graph_runner = None
    draft_graph_runner = None
    _ids_on_mids = False  # ``self.ids`` ends in the draft launch's drafts (``_setup``)

    def __init__(self, binding, built) -> None:
        self.binding = binding
        self.runner = built.runner
        self.model = built.model
        self.off: Optional[str] = None  # why the kernel serves no more rounds
        if int(binding.pull("verify_num_draft_tokens")) != ROWS:
            self.off = (
                f"{binding.pull('verify_num_draft_tokens')} verify rows a request"
            )
        self._ready = False
        self._rid = None  # the request the kernel served the last round of
        # a round of several requests: their (id, slot) in batch order, or None
        self._batch: Optional[tuple] = None
        self.multi = [0] * (MAX_REQUESTS + 1)  # rounds served, by requests
        self.multi_acc = [0] * (MAX_REQUESTS + 1)  # their tokens (read rounds)
        self.multi_read = [0] * (MAX_REQUESTS + 1)  # request-rounds behind them
        self._acc_owed: list = []  # (out slot, requests, round) not read yet
        self._req_slot = None
        self.served = self.declined = 0
        self.kernel_drafted = 0
        self.primed = 0  # first rounds on the kernel's draft launch
        self.first_acc = self.first_n = 0  # first rounds' accept lengths (stats)
        self._first_slot = None  # (out slot, served count) of the last first round
        self._why: dict[str, int] = {}
        self.early = False  # the rounds may end with ``_round_glue`` (``_setup``)
        # (request id, req_pool_idx, window slot, the row's tree-owned prefix) of the
        # draft launch issued at the end of the last round, or None
        self._early = None
        self.early_rounds = 0  # rounds that ended with ``_round_glue``
        self.early_refilled = 0  # early rounds that filled their page tables again
        self.early_checked = 0  # (EARLY_DRAFT 2) rounds checked against steps 1-3
        if self.runner.rank == 0:
            logger.info(
                "gfx1250 step: the DSpark runtime is bound%s",
                "" if self.off is None else f", but off: {self.off}",
            )

    # ------------------------------------------------------------ setup
    def _setup(self) -> Optional[str]:
        """The first round: the step's fixed-address inputs and SGLang's caches (the
        target's, and the draft's pool for the draft context and draft launch). Every
        rank reaches the same result (the pools are alike)."""
        b = self.binding
        dev = self.runner.device
        target = b.pull("target_model_runner")
        draft = b.pull("draft_model_runner")
        pool, dpool = target.token_to_kv_pool, draft.token_to_kv_pool
        for name, r in (("target", target), ("draft", draft)):
            if getattr(r.runner_ids, "is_translating", False):
                return f"the {name} runner translates KV ids (unified memory)"
        if getattr(pool, "full_to_swa_index_mapping", None) is None:
            return "the target pool has no full-to-SWA mapping"
        if getattr(dpool, "full_to_swa_index_mapping", None) is None:
            return "the draft pool has no full-to-SWA mapping"
        self.pool, self.dpool = pool, dpool
        self.req_to_token = target.req_to_token_pool.req_to_token
        # sized for the widest batch; a round of one request takes the first request's part
        # (the same addresses: one binding of the step's pointer tables for every width)
        most = self.runner.max_requests
        rows = most * ROWS
        self.all_ids = torch.zeros(rows, dtype=torch.int32, device=dev)
        self.all_verify_ids = torch.zeros(most, ROWS, dtype=torch.int64, device=dev)
        self.all_positions = torch.zeros(rows, dtype=torch.int64, device=dev)
        self.all_win_pos = torch.zeros(rows, dtype=torch.int64, device=dev)
        self.ids = self.all_ids[:ROWS]
        self.verify_ids = self.all_verify_ids[:1]
        self.positions = self.all_positions[:ROWS]
        self.win_pos = self.all_win_pos[:ROWS]
        self.win_loc = torch.zeros(ROWS, dtype=torch.int64, device=dev)
        # a round of several requests: its results, as the slots below
        self.all_out = torch.zeros(OUT_SLOTS, rows, dtype=torch.int64, pin_memory=True)
        self.all_acc = torch.zeros(OUT_SLOTS, most, dtype=torch.int32, pin_memory=True)
        # fused rounds: the epilogue writes the tokens and accept length here, so
        # copy_to_cpu copies nothing and frees no pinned block (a free records an event)
        self.out_slots = torch.zeros(
            OUT_SLOTS, ROWS, dtype=torch.int64, pin_memory=True
        )
        self.acc_slots = torch.zeros(OUT_SLOTS, 1, dtype=torch.int32, pin_memory=True)
        self.out_slot = 0
        offsets = b.pull("block_pos_offsets").view(-1).cpu()
        self._window_fill = torch.equal(
            offsets, torch.arange(ROWS, dtype=offsets.dtype)
        )
        self.all_table_rows = torch.arange(
            most, dtype=torch.int32, device=dev
        ).repeat_interleave(ROWS)
        self.table_rows = self.all_table_rows[:ROWS]
        tables = self.runner.tables
        self.all_lookback = torch.zeros(
            most, tables.lookup["depth"], dtype=torch.int32, device=dev
        )
        self.lookback = self.all_lookback[:1]
        self.all_states = {
            i: torch.zeros(most, 1, dtype=torch.int32, device=dev)
            for i in tables.state_layers
        }
        self.states = {i: t[:1] for i, t in self.all_states.items()}
        self.pages = StepPages(
            -(-(1 << 20) // (1 << D.WBLK_SH)) + 1, 1 << D.WBLK_SH, dev, most
        )
        why = None
        try:
            tables.bind_draft_caches(dpool, self.pages.draft)
            tables.bind_caches(pool)
        except MonoUnsupported as err:
            why = str(err)
        from .tables import group_agree

        if not group_agree(why is None, self.runner.cpu_group):
            return why or "another TP rank cannot bind SGLang's caches"
        self.history = self.model.model.engram_hasher.history
        self.ngram = target.ngram_embedding_manager
        # ``update_after_verify`` commits the anchor and accepted drafts to this history
        # (``EngramHasher.commit_after_verify``): the epilogue does the same
        self._commit_in_epilogue = (
            getattr(self.ngram, "engram_hasher", None) is self.model.model.engram_hasher
            and self.history.dtype == torch.int32
            and self.history.is_contiguous()
            and self.history.shape[1] <= 8  # the epilogue's lanes
        )
        # SGLang's future relay buffers, when its FutureMap adopted them: the epilogue
        # writes the round's sequence length and bonus there, so the scheduler's
        # publish and stash skip their scatters (``published_seq_lens`` /
        # ``published_bonus``, as the stock round's in-graph relay)
        # (a module import: its reads are declared under its file in SGLANG_READS)
        import sglang.srt.managers.overlap_utils as overlap_utils

        relay = getattr(overlap_utils, "_offered_relay", None)
        self.relay = (
            relay
            if relay is not None
            and relay.adopted
            and relay.new_seq_lens.shape[0] == self.req_to_token.shape[0]
            and relay.new_seq_lens.dtype == torch.int64
            and relay.output_tokens.dtype == torch.int64
            else None
        )
        # the glue writes the next round's window and its Engram lookback after the
        # commit, so it needs the window fill and the commit in the epilogue
        self.early = bool(
            EARLY_DRAFT and self._window_fill and self._commit_in_epilogue
        )
        if self.early:
            # the next round's positions and locations: two slots, so the glue never
            # rewrites the ones the current round gave SGLang (``out_cache_loc``)
            self.early_pos = torch.zeros(2, ROWS, dtype=torch.int64, device=dev)
            self.early_loc = torch.zeros(2, ROWS, dtype=torch.int64, device=dev)
            self._early_slot = 0
            # set by a glue launch whose next round starts past its host bound
            self.early_bad = torch.zeros(1, dtype=torch.int32, pin_memory=True)
            if EARLY_CHECK:
                self.check_pages = StepPages(
                    self.pages.full.shape[1], self.pages.page, dev
                )
            else:
                # the step ids end in the draft launch's own drafts, so an early round
                # needs no ``_round_mids``. Every other writer of the ids writes the
                # same words there, and every reader of the drafts runs behind a draft
                # launch that rewrote them. (The check also compares the int64 verify
                # ids, which only ``_round_mids`` writes in an early round.)
                self.ids = self.runner.step_ids_on_mids()
                self._ids_on_mids = True
        self._ready = True
        if self.runner.rank == 0 and EARLY_DRAFT:
            logger.info(
                "gfx1250 step: early draft launch %s%s%s",
                "on"
                if self.early
                else "off (needs the window fill and the Engram "
                "commit in the epilogue)",
                ", each early round checked" if self.early and EARLY_CHECK else "",
                ", step ids on the drafts (no _round_mids)"
                if self._ids_on_mids
                else "",
            )
        if self.runner.rank == 0:
            logger.info(
                "gfx1250 step: serving decode rounds of up to %d requests on SGLang's caches "
                "(draft SWA mapping %s the target's; relay buffers %s, window fill %s, "
                "Engram commit in the epilogue %s)",
                most if self._multi_ok() else 1,
                "is"
                if dpool.full_to_swa_index_mapping is pool.full_to_swa_index_mapping
                else "is not",
                "written" if self.relay is not None else "not written",
                "on" if self._window_fill else "off",
                "on" if self._commit_in_epilogue else "off",
            )
        return None

    def _multi_ok(self) -> bool:
        """Whether a round may hold several requests: its glue launches write the windows
        and commit the Engram history."""
        return self._window_fill and self._commit_in_epilogue

    # ------------------------------------------------------------ a round
    def _refusal(self, batch) -> Optional[str]:
        """Why the kernel does not serve this round, from host state every TP rank
        shares."""
        if self.off is not None:
            return self.off
        if not 1 <= len(batch.reqs) <= self.runner.max_requests:
            return f"{len(batch.reqs)} requests"
        if batch.return_logprob:
            return "logprobs"
        if (
            batch.spec_info is None
            or getattr(batch.spec_info, "bonus_tokens", None) is None
        ):
            return "no draft input"
        if (
            batch.seq_lens_cpu is None
            and getattr(batch.spec_info, "nxt_kv_lens_cpu", None) is None
        ):
            return "no host bound on the sequence length"
        info = batch.sampling_info
        if info is None:
            return "no sampling info"
        if info.facts.edits_logits:
            return "a logits stage (grammar, penalties, logit bias, custom processor)"
        if info.facts.seeded:
            return "a sampling seed"
        for req in batch.reqs:
            p = req.sampling_params
            if p.min_p > 0:
                return "min_p"
            if p.top_k not in (1, TOP_K_ALL, -1):
                return f"top_k {p.top_k}"
        return None

    def _length_refusal(self, prefix: int) -> Optional[str]:
        """Why the step cannot take a round after ``prefix`` tokens (a host bound):
        the page tables or ``step_refusal``. The same on every rank."""
        pages = self.pages.full.shape[1]
        if -(-prefix // self.pages.page) + 1 >= pages:
            return "a context past the page tables"
        if step_refusal(ROWS, prefix + ROWS, pages) is not None:
            return "a context past the index scorer or the window block table"
        return None

    def _decline(self, why: str) -> None:
        self.declined += 1
        if why not in self._why:
            self._why[why] = 0
            if self.runner.rank == 0:
                logger.info("gfx1250 step: a round runs SGLang's path: %s", why)
        self._why[why] += 1
        self.runner.drop_draft()
        self._rid = self._batch = None
        self._early = None

    def decode_round(self, batch, *, on_publish):
        why = self._refusal(batch)
        if why is None and not self._ready:
            why = self._setup()
            if why is not None:
                self.off = why
                if self.runner.rank == 0:
                    logger.warning(
                        "gfx1250 step: off, SGLang's path serves decode: %s", why
                    )
        several = len(batch.reqs) > 1
        if why is None and several and not self._multi_ok():
            why = f"{len(batch.reqs)} requests without the glue launches"
        if why is not None:
            self._decline(why)
            return None
        try:
            if several:
                return self._round_multi(batch, on_publish)
            self._batch = None
            return self._round(batch, on_publish)
        except MonoUnsupported as err:  # identical on every rank
            self.off = str(err)
            if self.runner.rank == 0:
                logger.warning(
                    "gfx1250 step: off, SGLang's path serves decode: %s", err
                )
            self._decline(self.off)
            return None

    def _round(self, batch, on_publish):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            make_next_draft_input,
        )
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            alloc_verify_window,
        )

        b, runner = self.binding, self.runner
        req = batch.reqs[0]
        if self._first_slot is not None and self.served >= self._first_slot[1] + 2:
            # SGLang read that round's results (copy_done) before launching this one
            self.first_acc += int(self.acc_slots[self._first_slot[0]][0])
            self.first_n += 1
            self._first_slot = None
        draft_input = batch.spec_info
        device = b.pull("device")
        target = b.pull("target_model_runner")
        bound = (
            batch.seq_lens_cpu
            if batch.seq_lens_cpu is not None
            else draft_input.nxt_kv_lens_cpu
        )
        prefix_bound = int(bound.max())
        why = self._length_refusal(prefix_bound)
        if why is not None:
            self._decline(why)
            return None
        kernel_drafts = runner.draft_held and req.rid == self._rid
        # the last round's glue wrote this round's window and inputs, and its draft
        # launch ran right after it
        early, self._early = self._early, None
        early_round = (
            early is not None
            and not kernel_drafts
            and early[0] == req.rid
            and early[1] == int(req.kv.req_pool_idx)
        )
        if early_round:
            if int(self.early_bad[0]):
                raise RuntimeError(
                    "gfx1250 step: an early draft launch ran past its host bound on "
                    "the sequence length (the early draft launch)"
                )
            kernel_drafts = True
        if not kernel_drafts:
            runner.drop_draft()
        # a request's first round: the kernel's draft launch from the prefill's draft
        # context, not SGLang's eager proposal (which adds GPU time before the target)
        prime = not kernel_drafts and runner._steps > 0
        first_round = not kernel_drafts
        batch.seq_lens.record_stream(torch.cuda.current_stream())

        proposer = b.pull("proposer")
        anchor_ids = None
        if not kernel_drafts and not prime and b.pull("prepare_inputs_once"):
            anchor_ids = proposer.draft_block_ids_view(
                bs=1, device=batch.seq_lens.device
            )
        slot = int(req.kv.req_pool_idx)
        if early_round:
            positions = self.early_pos[early[2]]
            batch.out_cache_loc = self.early_loc[early[2]]
            if int(req.kv.cache_protected_len) != early[3]:
                # SGLang inserted the row into the prefix tree after the glue read it
                # (a prefill's result is processed after the next launch): past the
                # old protected prefix the row may name the tree's pages, its own
                # freed. The step's page tables again; the rows did not move.
                self.pages.fill_window(
                    self.req_to_token[slot],
                    prefix_bound,
                    batch.seq_lens,
                    self.pool.full_to_swa_index_mapping,
                    self.dpool.full_to_swa_index_mapping,
                    self.win_pos,
                    self.win_loc,
                )
                self.early_refilled += 1
            if EARLY_CHECK:
                self._check_early(batch, slot, prefix_bound, early[2])
        elif kernel_drafts and self._window_fill:
            # no proposal reads the window: its positions and locations come from the
            # page fill's own launch (``alloc_verify_window`` gathers the same ones)
            positions = self.win_pos
            self.pages.fill_window(
                self.req_to_token[slot],
                prefix_bound,
                batch.seq_lens,
                self.pool.full_to_swa_index_mapping,
                self.dpool.full_to_swa_index_mapping,
                positions,
                self.win_loc,
            )
            batch.out_cache_loc = self.win_loc
        else:
            window = alloc_verify_window(
                batch=batch,
                bs=1,
                device=device,
                verify_num_draft_tokens=ROWS,
                block_pos_offsets=b.pull("block_pos_offsets"),
                model_runner=target,
                seq_lens_cpu=bound,
                bonus=(
                    draft_input.bonus_tokens.view(-1)
                    if anchor_ids is not None
                    else None
                ),
                anchor_ids=anchor_ids,
            )
            batch.out_cache_loc = window.verify_cache_loc
            positions = window.positions_2d.view(-1)
            self.pages.fill(
                self.req_to_token[slot],
                prefix_bound,
                positions,
                window.verify_cache_loc,
                self.pool.full_to_swa_index_mapping,
                self.dpool.full_to_swa_index_mapping,
            )
        if slot != self._req_slot:
            for t in self.states.values():
                t.fill_(slot)
            self._req_slot = slot
        p = req.sampling_params
        greedy = p.top_k == 1 or p.temperature == 0.0
        temps = [0.0 if greedy else float(p.temperature)]
        top_ps = [1.0 if greedy else float(p.top_p)]
        if early_round:
            self.kernel_drafted += 1
        elif kernel_drafts:
            # the held draft launch: after the pages of its block rows (this round's) are mapped
            runner.launch_draft()
            self.kernel_drafted += 1
        elif prime:
            # row 0 at the anchor (the last position with KV); the prologue below writes
            # this round's rows over these inputs
            torch.sub(positions, 1, out=self.positions)
            runner.prime_draft(
                self.ids,
                self.positions,
                self.table_rows,
                self.pages,
                self.states,
                self.lookback,
                [req.rid],
                temps,
                top_ps,
                draft_input.bonus_tokens,
            )
            kernel_drafts = True
            self.primed += 1
        else:
            with b.pull("draft_context")():
                proposal = proposer.propose(
                    batch=batch,
                    draft_input=draft_input,
                    verify_window=window,
                    bs=1,
                    device=device,
                    target_model=target.model,
                    sampling_info=batch.sampling_info,
                    anchor_prepared=anchor_ids is not None,
                )
            verify_ids = proposal.verify_ids
            if verify_ids is None:
                verify_ids = torch.cat(
                    [
                        proposal.draft_block_ids[:, :1],
                        proposal.draft_block.draft_tokens,
                    ],
                    dim=1,
                )
        if early_round:
            # the last round's glue and draft launch (and ``_round_mids`` under the
            # check) wrote ids, positions and lookback
            verify_ids = self.verify_ids
        else:
            # the step's ids, positions and Engram lookback in one launch
            history = self.history[slot]
            _round_prologue[(1,)](
                draft_input.bonus_tokens,
                runner.draft_ids(1),
                self.verify_ids if kernel_drafts else verify_ids.reshape(-1),
                positions,
                history,
                self.verify_ids,
                self.ids,
                self.positions,
                self.lookback,
                KERNEL_DRAFTS=kernel_drafts,
                ROWS=ROWS,
                DEPTH=history.numel(),
                DEPTH_P2=triton.next_power_of_2(history.numel()),
            )
            if kernel_drafts:
                verify_ids = self.verify_ids
        runner.step(
            self.ids,
            self.positions,
            self.table_rows,
            self.pages,
            self.states,
            self.lookback,
            [req.rid],
            temps,
            top_ps,
            end=prefix_bound + ROWS,
            kernel_drafts=kernel_drafts,
        )
        self._rid = req.rid
        # fused: the epilogue reads the scratch right behind the target launch, in stream
        # order, so no copy on a side stream and no wait for it
        nxt = None  # a host bound on the next round's sequence length: early draft
        tokens, verdict = runner.verify_outputs(1, copy=False)
        # the round's results and the Engram history commit in one launch (SGLang
        # zero-fills past the bonus)
        if self._commit_in_epilogue:
            # page-locked: no GPU reader, and SGLang's copy_to_cpu keeps host tensors
            # as they are (the host reads them after copy_done, behind this launch)
            k = self.out_slot % OUT_SLOTS
            self.out_slot += 1
            if first_round:
                self._first_slot = (k, self.served)
            accept_lens = self.acc_slots[k]
            out_tokens = self.out_slots[k : k + 1]
        else:  # the Engram update below reads accept_lens on the GPU
            accept_lens = torch.empty(1, dtype=torch.int32, device=device)
            out_tokens = torch.empty(1, ROWS, dtype=torch.int64, device=device)
        bonus = torch.empty(1, dtype=torch.int64, device=device)
        new_seq_lens = torch.empty_like(batch.seq_lens)
        history = self.history[slot]
        relay = self.relay if new_seq_lens.dtype == torch.int64 else None
        stop, stamps, stop_dst, stamps_dst = runner.status_slot()
        if self.early and runner.draft_held:
            nxt = self._early_bound(req, prefix_bound)
        if nxt is not None:
            self._early_glue(
                nxt,
                slot,
                tokens,
                verdict,
                batch.seq_lens,
                accept_lens,
                out_tokens,
                bonus,
                new_seq_lens,
                history,
                relay,
                (stop, stamps, stop_dst, stamps_dst),
            )
        else:
            _round_epilogue[(1,)](
                tokens,
                verdict,
                batch.seq_lens,
                accept_lens,
                out_tokens,
                bonus,
                new_seq_lens,
                history,
                self.ids,
                new_seq_lens if relay is None else relay.new_seq_lens[slot:],
                bonus if relay is None else relay.output_tokens[slot:],
                stop,
                stamps,
                stop_dst,
                stamps_dst,
                ROWS=ROWS,
                DEPTH=history.numel(),
                COMMIT=self._commit_in_epilogue,
                RELAY=relay is not None,
                NSTOP=stop.numel(),
                NSTAMP=stamps.numel(),
                NSTAMP_P2=triton.next_power_of_2(stamps.numel()),
            )
        if relay is not None:
            relay.published_seq_lens = new_seq_lens
            # this round's own tensors: the next batch may keep them
            relay.published_fresh = True
        if not self._commit_in_epilogue:
            self.ngram.update_after_verify(
                verify_ids_2d=verify_ids,
                req_pool_indices=batch.req_pool_indices,
                accept_lens=accept_lens,
            )
        if on_publish is not None:
            on_publish(new_seq_lens)
        if nxt is not None:
            # the draft launch of the next round; it writes its drafts into the step ids
            # itself (``_ids_on_mids``), else ``_round_mids`` copies them into the next
            # round's ids (the glue wrote the bonus in front of them)
            runner.launch_draft()
            if not self._ids_on_mids:
                _round_mids[(1,)](
                    runner.draft_ids(1), self.verify_ids, self.ids, ROWS=ROWS
                )
            self._early = (
                req.rid,
                slot,
                self._early_slot,
                int(req.kv.cache_protected_len),
            )
            self._early_slot ^= 1
            self.early_rounds += 1
        self.served += 1
        if self.runner.rank == 0 and (self.served + self.declined) % STATS_ROUNDS == 0:
            logger.info(
                "gfx1250 step: %d rounds served (%d on kernel drafts, %d first rounds "
                "primed, first-round accept len %.2f over %d), %d declined %s",
                self.served,
                self.kernel_drafted,
                self.primed,
                self.first_acc / max(self.first_n, 1),
                self.first_n,
                self.declined,
                self._why,
            )
            if self.early:
                logger.info(
                    "gfx1250 step: %d rounds ended with the early draft launch "
                    "(%d page tables filled again)%s",
                    self.early_rounds,
                    self.early_refilled,
                    f", {self.early_checked} checked" if EARLY_CHECK else "",
                )
        next_draft_input = make_next_draft_input(
            bonus_tokens=bonus, new_seq_lens=new_seq_lens
        )
        if relay is not None:
            relay.published_bonus = next_draft_input.bonus_tokens
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=out_tokens.view(-1),
            accept_lens=accept_lens,
            block_accept_lens=accept_lens,
            can_run_cuda_graph=True,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=ROWS,
            new_seq_lens=new_seq_lens,
        )

    def _count_accepted(self) -> None:
        """Adds the accept lengths of the rounds SGLang has read (as ``_first_slot``)."""
        while self._acc_owed and self.served >= self._acc_owed[0][2] + 2:
            k, n, _ = self._acc_owed.pop(0)
            self.multi_acc[n] += int(self.all_acc[k, :n].sum())
            self.multi_read[n] += n

    def _round_multi(self, batch, on_publish):
        """A round of several requests: ``_round`` for each of them in the same launches,
        without its early draft launch. Request q has rows ``6 q .. 6 q + 5`` of the step
        and row q of the page tables, ring states and lookback."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            make_next_draft_input,
        )

        b, runner = self.binding, self.runner
        n = len(batch.reqs)
        rows = n * ROWS
        draft_input = batch.spec_info
        bound = (
            batch.seq_lens_cpu
            if batch.seq_lens_cpu is not None
            else draft_input.nxt_kv_lens_cpu
        )
        prefix_bound = int(bound.max())
        why = self._length_refusal(prefix_bound)
        if why is not None:
            self._decline(why)
            return None
        self._count_accepted()
        self._early = None
        rids = [req.rid for req in batch.reqs]
        slots = [int(req.kv.req_pool_idx) for req in batch.reqs]
        members = tuple(zip(rids, slots))
        held = runner.draft_held and members == self._batch
        if not held:
            runner.drop_draft()
        # the first launch of the server has no step to prime from: SGLang's proposal
        prime = not held and runner._steps > 0
        batch.seq_lens.record_stream(torch.cuda.current_stream())
        slots_dev = batch.req_pool_indices
        ids, positions = self.all_ids[:rows], self.all_positions[:rows]
        lookback = self.all_lookback[:n]
        states = {i: t[:n] for i, t in self.all_states.items()}
        if members != self._batch:
            for t in states.values():
                t[:, 0].copy_(slots_dev)
            self._req_slot = None  # the ring of ``_round``'s one request
        window, anchor_ids = None, None
        if not held and not prime:
            window, anchor_ids = self._proposal_window(batch, n, bound)
        win_pos = self.all_win_pos[:rows]
        win_loc = torch.empty(rows, dtype=torch.int64, device=positions.device)
        self.pages.fill_windows(
            self.req_to_token,
            slots_dev,
            prefix_bound,
            batch.seq_lens,
            self.pool.full_to_swa_index_mapping,
            self.dpool.full_to_swa_index_mapping,
            win_pos,
            win_loc,
        )
        batch.out_cache_loc = win_loc
        temps, top_ps = [], []
        for req in batch.reqs:
            p = req.sampling_params
            greedy = p.top_k == 1 or p.temperature == 0.0
            temps.append(0.0 if greedy else float(p.temperature))
            top_ps.append(1.0 if greedy else float(p.top_p))
        kernel_drafts = held or prime
        proposed = None
        if held:
            runner.launch_draft()  # the pages of its block rows are mapped above
            self.kernel_drafted += 1
        elif prime:
            # row 0 of each request at its anchor; the prologue below writes this round's rows
            torch.sub(win_pos, 1, out=positions)
            runner.prime_draft(
                ids,
                positions,
                self.all_table_rows[:rows],
                self.pages,
                states,
                lookback,
                rids,
                temps,
                top_ps,
                draft_input.bonus_tokens,
            )
            self.primed += 1
        else:
            proposed = self._propose(batch, n, window, anchor_ids)
        verify_ids = self.all_verify_ids[:n]
        _round_prologue_multi[(n,)](
            draft_input.bonus_tokens,
            runner.draft_ids(n),
            verify_ids if kernel_drafts else proposed.reshape(-1),
            win_pos,
            self.history,
            slots_dev,
            verify_ids,
            ids,
            positions,
            lookback,
            self.history.stride(0),
            lookback.stride(0),
            KERNEL_DRAFTS=kernel_drafts,
            ROWS=ROWS,
            DEPTH=self.history.shape[1],
            DEPTH_P2=triton.next_power_of_2(self.history.shape[1]),
        )
        runner.step(
            ids,
            positions,
            self.all_table_rows[:rows],
            self.pages,
            states,
            lookback,
            rids,
            temps,
            top_ps,
            end=prefix_bound + ROWS,
            kernel_drafts=kernel_drafts,
        )
        self._rid, self._batch = None, members
        tokens, verdict = runner.verify_outputs(n, copy=False)
        k = self.out_slot % OUT_SLOTS
        self.out_slot += 1
        accept_lens, out_tokens = self.all_acc[k, :n], self.all_out[k, :rows]
        self._acc_owed.append((k, n, self.served))
        bonus = torch.empty(n, dtype=torch.int64, device=positions.device)
        new_seq_lens = torch.empty_like(batch.seq_lens)
        relay = self.relay if new_seq_lens.dtype == torch.int64 else None
        stop, stamps, stop_dst, stamps_dst = runner.status_slot()
        _round_epilogue_multi[(n,)](
            tokens,
            verdict,
            batch.seq_lens,
            accept_lens,
            out_tokens,
            bonus,
            new_seq_lens,
            self.history,
            ids,
            slots_dev,
            new_seq_lens if relay is None else relay.new_seq_lens,
            bonus if relay is None else relay.output_tokens,
            stop,
            stamps,
            stop_dst,
            stamps_dst,
            self.history.stride(0),
            ROWS=ROWS,
            DEPTH=self.history.shape[1],
            RELAY=relay is not None,
            NSTOP=stop.numel(),
            NSTAMP=stamps.numel(),
            NSTAMP_P2=triton.next_power_of_2(stamps.numel()),
        )
        if relay is not None:
            relay.published_seq_lens = new_seq_lens
            # this round's own tensors: the next batch may keep them
            relay.published_fresh = True
        if on_publish is not None:
            on_publish(new_seq_lens)
        self.served += 1
        self.multi[n] += 1
        if runner.rank == 0 and (self.served + self.declined) % STATS_ROUNDS == 0:
            logger.info(
                "gfx1250 step: %d rounds served (%d on kernel drafts, %d primed), %d "
                "declined %s; by requests: %s",
                self.served,
                self.kernel_drafted,
                self.primed,
                self.declined,
                self._why,
                ", ".join(
                    f"{q}: {c} rounds, {self.multi_acc[q] / max(self.multi_read[q], 1):.2f} "
                    "tokens a request"
                    for q, c in enumerate(self.multi)
                    if c
                ),
            )
        next_draft_input = make_next_draft_input(
            bonus_tokens=bonus, new_seq_lens=new_seq_lens
        )
        if relay is not None:
            relay.published_bonus = next_draft_input.bonus_tokens
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=out_tokens,
            accept_lens=accept_lens,
            block_accept_lens=accept_lens,
            can_run_cuda_graph=True,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=ROWS,
            new_seq_lens=new_seq_lens,
        )

    def _proposal_window(self, batch, n: int, bound):
        """The verify window SGLang's proposal reads, and its anchor ids (as its own round)."""
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            alloc_verify_window,
        )

        b = self.binding
        anchor_ids = None
        if b.pull("prepare_inputs_once"):
            anchor_ids = b.pull("proposer").draft_block_ids_view(
                bs=n, device=batch.seq_lens.device
            )
        window = alloc_verify_window(
            batch=batch,
            bs=n,
            device=b.pull("device"),
            verify_num_draft_tokens=ROWS,
            block_pos_offsets=b.pull("block_pos_offsets"),
            model_runner=b.pull("target_model_runner"),
            seq_lens_cpu=bound,
            bonus=(
                batch.spec_info.bonus_tokens.view(-1)
                if anchor_ids is not None
                else None
            ),
            anchor_ids=anchor_ids,
        )
        return window, anchor_ids

    def _propose(self, batch, n: int, window, anchor_ids) -> torch.Tensor:
        """SGLang's DSpark proposal: the verify ids ``[n, 6]``."""
        b = self.binding
        with b.pull("draft_context")():
            proposal = b.pull("proposer").propose(
                batch=batch,
                draft_input=batch.spec_info,
                verify_window=window,
                bs=n,
                device=b.pull("device"),
                target_model=b.pull("target_model_runner").model,
                sampling_info=batch.sampling_info,
                anchor_prepared=anchor_ids is not None,
            )
        if proposal.verify_ids is not None:
            return proposal.verify_ids
        return torch.cat(
            [proposal.draft_block_ids[:, :1], proposal.draft_block.draft_tokens], dim=1
        )

    def _early_bound(self, req, prefix_bound: int) -> Optional[int]:
        """A host bound on the next round's sequence length when SGLang has already
        allocated the next round's rows (its decode-ahead), else None. The same on every
        rank (host state).

        SGLang commits a round's tokens on the host one round late
        (``kv_committed_len``), so this round starts at most ``ROWS`` past it and the
        next round at most ``2 * ROWS`` past it."""
        nxt = min(prefix_bound, int(req.kv.kv_committed_len) + ROWS) + ROWS
        if nxt + ROWS > int(req.kv.kv_allocated_len):
            return None
        if self._length_refusal(nxt) is not None:
            return None
        return nxt

    def _early_glue(
        self,
        nxt,
        slot,
        tokens,
        verdict,
        seq_lens,
        accept_lens,
        out_tokens,
        bonus,
        new_seq_lens,
        history,
        relay,
        status,
    ) -> None:
        """``_round_glue``: the round's results as ``_round_epilogue`` (with the Engram
        commit), and the next round's window as ``StepPages.fill_window`` with the host
        bound ``nxt``, its positions, bonus id and lookback as ``_round_prologue``."""
        stop, stamps, stop_dst, stamps_dst = status
        P = self.pages.page
        k = self._early_slot
        last = (nxt + ROWS - 1) // P + 1  # pages the next round's rows can reach
        _round_glue[(triton.cdiv(last, FILL_BLOCK),)](
            tokens,
            verdict,
            seq_lens,
            accept_lens,
            out_tokens,
            bonus,
            new_seq_lens,
            history,
            self.ids,
            new_seq_lens if relay is None else relay.new_seq_lens[slot:],
            bonus if relay is None else relay.output_tokens[slot:],
            stop,
            stamps,
            stop_dst,
            stamps_dst,
            self.req_to_token[slot],
            self.pool.full_to_swa_index_mapping,
            self.dpool.full_to_swa_index_mapping,
            self.pages.full,
            self.pages.window,
            self.pages.draft,
            -(-nxt // P),
            last,
            nxt,
            self.early_pos[k],
            self.early_loc[k],
            self.positions,
            self.verify_ids,
            self.lookback,
            self.early_bad,
            P=P,
            ROWS=ROWS,
            DEPTH=history.numel(),
            RELAY=relay is not None,
            NSTOP=stop.numel(),
            NSTAMP=stamps.numel(),
            NSTAMP_P2=triton.next_power_of_2(stamps.numel()),
            BLOCK=FILL_BLOCK,
        )

    def _check_early(self, batch, slot: int, prefix_bound: int, k: int) -> None:
        """(``EARLY_CHECK``) This round's window and step inputs, which
        the last round's glue and ``_round_mids`` wrote, against what steps 1-3 of a
        round on the held draft launch write (host syncs). Raises on a difference."""
        P = self.pages.page
        seq = int(batch.seq_lens[0])
        dev = self.positions.device
        pos = torch.arange(seq, seq + ROWS, dtype=torch.int64, device=dev)
        loc = self.req_to_token[slot][pos].to(torch.int64)
        chk = self.check_pages
        cpos = torch.empty_like(pos)
        cloc = torch.empty_like(pos)
        chk.fill_window(
            self.req_to_token[slot],
            prefix_bound,
            batch.seq_lens,
            self.pool.full_to_swa_index_mapping,
            self.dpool.full_to_swa_index_mapping,
            cpos,
            cloc,
        )
        reach = (seq + ROWS - 1) // P + 1  # the pages the step reads
        # of the SWA pools only the sliding window's: SGLang may evict the older ones
        # between the two rounds
        lo = max(seq - D.WINDOW + 1, 0) // P
        bonus = batch.spec_info.bonus_tokens.view(-1)[:1].to(torch.int64)
        vids = torch.cat([bonus, self.runner.draft_ids(1).view(-1).to(torch.int64)])
        look = self.history[slot].flip(0).to(torch.int32)
        pairs = {
            "positions": (self.positions, pos),
            "window positions": (self.early_pos[k], cpos),
            "window locations": (self.early_loc[k], cloc),
            "locations": (cloc, loc),
            "full pages": (self.pages.full[0, :reach], chk.full[0, :reach]),
            "window pages": (self.pages.window[0, lo:reach], chk.window[0, lo:reach]),
            "draft pages": (self.pages.draft[0, lo:reach], chk.draft[0, lo:reach]),
            "verify ids": (self.verify_ids.view(-1), vids),
            "ids": (self.ids, vids.to(torch.int32)),
            "lookback": (self.lookback[0, : look.numel()], look),
        }
        bad = [
            name for name, (got, want) in pairs.items() if not torch.equal(got, want)
        ]
        if bad:
            raise RuntimeError(
                f"gfx1250 step: an early round's inputs differ from the late path's: "
                f"{bad} (sequence length {seq}, slot {slot})"
            )
        self.early_checked += 1

    def reset_cache(self) -> None:
        """SGLang freed every KV slot: no held draft launch may write into them (an
        early one was issued before, in stream order)."""
        self.runner.drop_draft()
        self._rid = self._batch = None
        self._early = None


# page-locked result slots of the fused rounds; SGLang reads a round's results within
# two steps (overlap), so 8 leaves room
OUT_SLOTS = 8
# a round's next draft launch follows its target launch at once when SGLang has
# allocated the next round's rows (``_round_glue``): the TP8 setup (on at TP8 only)
EARLY_DRAFT = D.TP == 8
# tests set it: each early round is also checked against the late path (host syncs)
EARLY_CHECK = False


@triton.jit
def _round_prologue(
    BONUS,
    MIDS,
    VIN,
    POS_IN,
    HIST,
    VIDS,
    IDS,
    POS,
    LOOK,
    KERNEL_DRAFTS: tl.constexpr,
    ROWS: tl.constexpr,
    DEPTH: tl.constexpr,
    DEPTH_P2: tl.constexpr,
):
    """The step's inputs: the verify ids (the bonus, then the kernel's held drafts; or
    the proposal's ids), their int32 copy, the positions and the Engram lookback (the
    request's history row, newest first)."""
    r = tl.arange(0, 8)
    on = r < ROWS
    if KERNEL_DRAFTS:
        mids = tl.load(MIDS + r - 1, mask=on & (r > 0), other=0).to(tl.int64)
        v = tl.where(r == 0, tl.load(BONUS).to(tl.int64), mids)
        tl.store(VIDS + r, v, mask=on)
    else:
        v = tl.load(VIN + r, mask=on, other=0).to(tl.int64)
    tl.store(IDS + r, v.to(tl.int32), mask=on)
    tl.store(POS + r, tl.load(POS_IN + r, mask=on, other=0).to(tl.int64), mask=on)
    k = tl.arange(0, DEPTH_P2)
    h = tl.load(HIST + (DEPTH - 1 - k), mask=k < DEPTH, other=0)
    tl.store(LOOK + k, h.to(tl.int32), mask=k < DEPTH)


@triton.jit
def _round_epilogue(
    TOK,
    VERDICT,
    SEQ,
    ACC,
    OUT,
    BONUS,
    NEWSEQ,
    HIST,
    IDS,
    RSEQ,
    RBONUS,
    STOP,
    STAMPS,
    STOP_DST,
    STAMPS_DST,
    ROWS: tl.constexpr,
    DEPTH: tl.constexpr,
    COMMIT: tl.constexpr,
    RELAY: tl.constexpr,
    NSTOP: tl.constexpr,
    NSTAMP: tl.constexpr,
    NSTAMP_P2: tl.constexpr,
):
    """A round's results from the kernel's tokens (-1 past the emitted ones) and
    verdict (row 0: the accepted drafts). ``COMMIT``: also the request's Engram history
    row (oldest first), as ``EngramHasher.commit_after_verify``: the last DEPTH tokens
    of the history followed by the anchor and the accepted drafts (``IDS``). ``RELAY``:
    also the new length and the bonus to the request's rows of SGLang's future relay
    buffers (``RSEQ``, ``RBONUS``). Always: the target launch's STOP area and stamps to
    their page-locked slots (``StepRunner.status_slot``)."""
    r = tl.arange(0, 8)
    on = r < ROWS
    acc = tl.load(VERDICT).to(tl.int64)
    t = tl.maximum(tl.load(TOK + r, mask=on, other=0).to(tl.int64), 0)
    tl.store(OUT + r, t, mask=on)
    tl.store(BONUS + r * 0, t, mask=on & (r == acc))
    tl.store(ACC, (acc + 1).to(tl.int32))
    seq = tl.load(SEQ)
    tl.store(NEWSEQ, seq + (acc + 1).to(seq.dtype))
    w = tl.arange(0, NSTOP)
    tl.store(STOP_DST + w, tl.load(STOP + w, volatile=True))
    c = tl.arange(0, NSTAMP_P2)
    tl.store(STAMPS_DST + c, tl.load(STAMPS + c, mask=c < NSTAMP), mask=c < NSTAMP)
    if RELAY:
        tl.store(RSEQ, (seq + (acc + 1).to(seq.dtype)).to(tl.int64))
        tl.store(RBONUS + r * 0, t, mask=on & (r == acc))
    if COMMIT:
        k = tl.arange(0, 8)
        j = k + acc + 1  # index into (history, then the verify ids)
        keep = k < DEPTH
        old = tl.load(HIST + j, mask=keep & (j < DEPTH), other=0)
        new = tl.load(IDS + (j - DEPTH), mask=keep & (j >= DEPTH), other=0)
        row = tl.where(j < DEPTH, old, new)
        tl.debug_barrier()  # every read of the row before any write to it
        tl.store(HIST + k, row, mask=keep)


@triton.jit
def _round_prologue_multi(
    BONUS,
    MIDS,
    VIN,
    POS_IN,
    HIST,
    SLOTS,
    VIDS,
    IDS,
    POS,
    LOOK,
    hstride,
    lstride,
    KERNEL_DRAFTS: tl.constexpr,
    ROWS: tl.constexpr,
    DEPTH: tl.constexpr,
    DEPTH_P2: tl.constexpr,
):
    """``_round_prologue`` for request ``program_id`` of a batch: its rows of every input,
    its history row ``SLOTS[q]``."""
    q = tl.program_id(0)
    r = tl.arange(0, 8)
    on = r < ROWS
    at = q * ROWS + r
    if KERNEL_DRAFTS:
        mids = tl.load(MIDS + q * (ROWS - 1) + r - 1, mask=on & (r > 0), other=0).to(
            tl.int64
        )
        v = tl.where(r == 0, tl.load(BONUS + q).to(tl.int64), mids)
        tl.store(VIDS + at, v, mask=on)
    else:
        v = tl.load(VIN + at, mask=on, other=0).to(tl.int64)
    tl.store(IDS + at, v.to(tl.int32), mask=on)
    tl.store(POS + at, tl.load(POS_IN + at, mask=on, other=0).to(tl.int64), mask=on)
    hist = HIST + tl.load(SLOTS + q).to(tl.int64) * hstride
    k = tl.arange(0, DEPTH_P2)
    h = tl.load(hist + (DEPTH - 1 - k), mask=k < DEPTH, other=0)
    tl.store(LOOK + q * lstride + k, h.to(tl.int32), mask=k < DEPTH)


@triton.jit
def _round_epilogue_multi(
    TOK,
    VERDICT,
    SEQ,
    ACC,
    OUT,
    BONUS,
    NEWSEQ,
    HIST,
    IDS,
    SLOTS,
    RSEQ,
    RBONUS,
    STOP,
    STAMPS,
    STOP_DST,
    STAMPS_DST,
    hstride,
    ROWS: tl.constexpr,
    DEPTH: tl.constexpr,
    RELAY: tl.constexpr,
    NSTOP: tl.constexpr,
    NSTAMP: tl.constexpr,
    NSTAMP_P2: tl.constexpr,
):
    """``_round_epilogue`` with ``COMMIT`` for request ``program_id`` of a batch. ``HIST``,
    ``RSEQ`` and ``RBONUS`` are whole buffers, a row a slot (``SLOTS[q]``); program 0 also
    writes the STOP area and the stamps to their page-locked slots."""
    q = tl.program_id(0)
    slot = tl.load(SLOTS + q).to(tl.int64)
    r = tl.arange(0, 8)
    on = r < ROWS
    acc = tl.load(VERDICT + q).to(tl.int64)
    t = tl.maximum(tl.load(TOK + q * ROWS + r, mask=on, other=0).to(tl.int64), 0)
    tl.store(OUT + q * ROWS + r, t, mask=on)
    tl.store(BONUS + q + r * 0, t, mask=on & (r == acc))
    tl.store(ACC + q, (acc + 1).to(tl.int32))
    seq = tl.load(SEQ + q)
    new = seq + (acc + 1).to(seq.dtype)
    tl.store(NEWSEQ + q, new)
    if q == 0:
        w = tl.arange(0, NSTOP)
        tl.store(STOP_DST + w, tl.load(STOP + w, volatile=True))
        c = tl.arange(0, NSTAMP_P2)
        tl.store(STAMPS_DST + c, tl.load(STAMPS + c, mask=c < NSTAMP), mask=c < NSTAMP)
    if RELAY:
        tl.store(RSEQ + slot, new.to(tl.int64))
        tl.store(RBONUS + slot + r * 0, t, mask=on & (r == acc))
    hist = HIST + slot * hstride
    k = tl.arange(0, 8)
    j = k + acc + 1  # index into (history, then the verify ids)
    keep = k < DEPTH
    old = tl.load(hist + j, mask=keep & (j < DEPTH), other=0)
    ids = tl.load(IDS + q * ROWS + (j - DEPTH), mask=keep & (j >= DEPTH), other=0)
    row = tl.where(j < DEPTH, old, ids)
    tl.debug_barrier()  # every read of the row before any write to it
    tl.store(hist + k, row, mask=keep)


@triton.jit
def _round_glue(
    TOK,
    VERDICT,
    SEQ,
    ACC,
    OUT,
    BONUS,
    NEWSEQ,
    HIST,
    IDS,
    RSEQ,
    RBONUS,
    STOP,
    STAMPS,
    STOP_DST,
    STAMPS_DST,
    ROW,
    SWA,
    DSWA,
    FULL,
    WIN,
    DRAFT,
    n,
    last,
    nxt,
    POSW,
    LOCW,
    POS,
    VIDS,
    LOOK,
    BAD,
    P: tl.constexpr,
    ROWS: tl.constexpr,
    DEPTH: tl.constexpr,
    RELAY: tl.constexpr,
    NSTOP: tl.constexpr,
    NSTAMP: tl.constexpr,
    NSTAMP_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``_round_epilogue`` (with ``COMMIT``) and the next round's inputs in one launch.

    Program 0 writes the round's results and commits the Engram history row as the
    epilogue does. For the next round, which starts at ``new = SEQ + accepted + 1``, it
    also writes its positions (``POS``, ``POSW``) and locations (``LOCW``), its first
    verify id (the bonus, at ``VIDS[0]`` and ``IDS[0]``) and its Engram lookback
    (``LOOK``: the committed row, newest first), as ``_round_prologue`` would. Every
    program fills its block of the next round's page tables, as ``_fill_pages`` with
    ``WINDOW`` at sequence length ``new`` (``n`` and ``last`` from the host bound
    ``nxt``). ``BAD[0]`` is set to 1 when ``new > nxt``: the host bound was wrong."""
    pid = tl.program_id(0)
    r = tl.arange(0, 8)
    p0 = (r * 0 + pid) == 0  # program 0 (a vector: masks of 8 lanes)
    on = r < ROWS
    acc = tl.load(VERDICT).to(tl.int64)
    seq = tl.load(SEQ)
    new = seq + (acc + 1).to(seq.dtype)
    # the round's results (program 0)
    t = tl.maximum(tl.load(TOK + r, mask=on & p0, other=0).to(tl.int64), 0)
    tl.store(OUT + r, t, mask=on & p0)
    tl.store(BONUS + r * 0, t, mask=on & (r == acc) & p0)
    tl.store(ACC + r * 0, (acc + 1).to(tl.int32) + r * 0, mask=(r == 0) & p0)
    tl.store(NEWSEQ + r * 0, new + r * 0, mask=(r == 0) & p0)
    w = tl.arange(0, NSTOP)
    w0 = (w * 0 + pid) == 0
    tl.store(STOP_DST + w, tl.load(STOP + w, mask=w0, volatile=True), mask=w0)
    c = tl.arange(0, NSTAMP_P2)
    c0 = (c < NSTAMP) & ((c * 0 + pid) == 0)
    tl.store(STAMPS_DST + c, tl.load(STAMPS + c, mask=c0), mask=c0)
    if RELAY:
        tl.store(RSEQ + r * 0, new.to(tl.int64) + r * 0, mask=(r == 0) & p0)
        tl.store(RBONUS + r * 0, t, mask=on & (r == acc) & p0)
    # the Engram commit and the next round's lookback, both from the row before the
    # commit: committed word m is word m + acc + 1 of (history, then the verify ids),
    # and lookback column k is committed word DEPTH - 1 - k
    k = tl.arange(0, 8)
    keep = (k < DEPTH) & p0
    j = k + acc + 1
    old = tl.load(HIST + j, mask=keep & (j < DEPTH), other=0)
    ids = tl.load(IDS + (j - DEPTH), mask=keep & (j >= DEPTH), other=0)
    row = tl.where(j < DEPTH, old, ids)
    jl = DEPTH + acc - k
    old = tl.load(HIST + jl, mask=keep & (jl < DEPTH), other=0)
    ids = tl.load(IDS + (jl - DEPTH), mask=keep & (jl >= DEPTH), other=0)
    look = tl.where(jl < DEPTH, old, ids)
    bonus = tl.sum(tl.where(on & (r == acc), t, 0), axis=0)
    tl.debug_barrier()  # every read of the row and of IDS before any write to them
    tl.store(HIST + k, row, mask=keep)
    tl.store(LOOK + k, look.to(tl.int32), mask=keep)
    tl.store(VIDS + r * 0, bonus + r * 0, mask=(r == 0) & p0)
    tl.store(IDS + r * 0, (bonus + r * 0).to(tl.int32), mask=(r == 0) & p0)
    past = (r * 0 + new) > nxt
    tl.store(BAD + r * 0, (r * 0 + 1).to(tl.int32), mask=(r == 0) & p0 & past)
    # the next round's page tables (every program), as _fill_pages with WINDOW
    i = pid * BLOCK + tl.arange(0, BLOCK)
    known = i < n
    first = tl.load(ROW + i.to(tl.int64) * P, mask=known, other=0).to(tl.int64)
    f = _page_of(first, P)
    wp = _page_of(tl.load(SWA + first, mask=known, other=0).to(tl.int64), P)
    d = _page_of(tl.load(DSWA + first, mask=known, other=0).to(tl.int64), P)
    hit = i < 0
    s = new.to(tl.int64)
    for q in tl.static_range(ROWS):
        pos = s + q
        # (BAD) never read past the allocation the host bound vouches for
        loc = tl.load(ROW + tl.minimum(pos, nxt + ROWS - 1)).to(tl.int64)
        tl.store(POSW + q + r * 0, pos + r * 0, mask=(r == 0) & p0)
        tl.store(LOCW + q + r * 0, loc + r * 0, mask=(r == 0) & p0)
        tl.store(POS + q + r * 0, pos + r * 0, mask=(r == 0) & p0)
        hit_q = i == pos // P
        hit = hit | hit_q
        f = tl.where(hit_q, _page_of(loc, P), f)
        wp = tl.where(hit_q, _page_of(tl.load(SWA + loc).to(tl.int64), P), wp)
        d = tl.where(hit_q, _page_of(tl.load(DSWA + loc).to(tl.int64), P), d)
    put = (known | hit) & (i < last)
    tl.store(FULL + i, f, mask=put)
    tl.store(WIN + i, wp, mask=put)
    tl.store(DRAFT + i, d, mask=put)


@triton.jit
def _round_mids(MIDS, VIDS, IDS, ROWS: tl.constexpr):
    """The next round's drafts (the draft launch's Markov block) behind the bonus
    ``_round_glue`` wrote: verify ids 1..ROWS-1, as ``_round_prologue`` with
    ``KERNEL_DRAFTS``."""
    r = tl.arange(0, 8)
    on = (r > 0) & (r < ROWS)
    v = tl.load(MIDS + r - 1, mask=on, other=0).to(tl.int64)
    tl.store(VIDS + r, v, mask=on)
    tl.store(IDS + r, v.to(tl.int32), mask=on)
