# SPDX-License-Identifier: Apache-2.0
"""The gfx1250 step kernel's check mode (``SGLANG_AMD_MONO_CHECK=1``): SGLang serves every
step; before each DSpark verify step of one request (6 rows) the kernel's preparation and
target launches run on the same inputs and caches, and the log compares them with
SGLang's verify forward that follows.

The kernel runs first: its target launch writes the step's rows into the sliding-window,
compressed and index caches and the compressor state, and SGLang's forward rewrites the
same locations, so every later step reads what SGLang wrote. The kernel's draft context
writes go to a private cache (``tables``), and its draft launch is not issued.

A step's log line (rank 0) gives, by row: the relative error and cosine of the kernel's
logits (its final hidden states through SGLang's LM head) against SGLang's, and whether
their top tokens agree; for a greedy request, whether the kernel's verified tokens are
the greedy verification of SGLang's logits; and the target launch's GPU time (host
events around the two launches, and the launch's own stamps).

It wraps ``TargetVerifyExecutor._forward_prepared_verify``: a check, not a replacement;
every rank runs it on every verify step, so the collectives inside line up.
"""

from __future__ import annotations

import logging
import os

import torch

from .inputs import StepPages, engram_lookback
from .kernels import dims as D
from .weights import MonoUnsupported

logger = logging.getLogger(__name__)

VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
ROWS = D.ROWS_PER_REQ
LAYER_STEPS = 3  # steps whose window records are compared layer by layer
LONG_POSITION = 640  # past index_topk (512) by a margin
DUMP_ENV = (
    "SGLANG_AMD_MONO_CHECK_DUMP"  # a directory: rank 0 saves those steps' tensors there
)

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/speculative/dspark_components/dspark_verify.py": (
        "TargetVerifyExecutor",
        "_forward_prepared_verify",
        "TargetVerifyExecutor._forward_prepared_verify(batch)",
        "TargetVerifyExecutor._forward_prepared_verify(verify_input)",
        "target_worker",
        "logits_output",
    ),
    "srt/speculative/dflash_info.py": ("draft_token", "positions", "draft_token_num"),
    "srt/managers/schedule_batch.py": (
        "req_pool_indices",
        "out_cache_loc",
        "req_to_token_pool",
        "sampling_info",
    ),
    "srt/sampling/sampling_batch_info.py": ("temperatures", "top_ps", "top_ks"),
    "srt/mem_cache/deepseek_v4_memory_pool.py": ("full_to_swa_index_mapping",),
    "srt/mem_cache/memory_pool.py": ("req_to_token",),
    "srt/model_executor/model_runner.py": ("token_to_kv_pool",),
    "srt/layers/logits_processor.py": ("next_token_logits",),
    "srt/layers/engram.py": ("history",),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_gather",),
}


class Checker:
    """One rank's check of the step kernel against SGLang's verify forward."""

    def __init__(self, runner, model) -> None:
        self.runner, self.model = runner, model
        dev = runner.device
        self.ids = torch.zeros(ROWS, dtype=torch.int32, device=dev)
        self.positions = torch.zeros(ROWS, dtype=torch.int64, device=dev)
        self.table_rows = torch.zeros(ROWS, dtype=torch.int32, device=dev)
        self.lookback = torch.zeros(
            1, runner.tables.lookup["depth"], dtype=torch.int32, device=dev
        )
        self.states = {
            i: torch.zeros(1, 1, dtype=torch.int32, device=dev)
            for i in runner.tables.state_layers
        }
        self.pages = StepPages(
            -(-(1 << 20) // (1 << D.WBLK_SH)) + 1, 1 << D.WBLK_SH, dev
        )
        self.steps = self.skipped = self.long_steps = 0
        self.rows = self.top_same = self.greedy_steps = self.tokens_same = 0
        self.ev = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        self.why_skipped: set[str] = set()

    # ------------------------------------------------------------ a step
    def refusal(self, batch, verify_input) -> str | None:
        """Why this verify step is not checked (decided from host state every rank shares)."""
        if verify_input.draft_token_num != ROWS:
            return f"{verify_input.draft_token_num} rows a request"
        if batch.req_pool_indices is None or batch.req_pool_indices.numel() != 1:
            return "not one request"
        if verify_input.draft_token.numel() != ROWS:
            return "a ragged verify"
        return None

    def run(self, orig, executor, batch, verify_input, *args, **kwargs):
        why = self.refusal(batch, verify_input)
        if why is not None:
            self.skipped += 1
            if why not in self.why_skipped:
                self.why_skipped.add(why)
                logger.info("gfx1250 step check: a verify step is not checked: %s", why)
            return orig(
                executor, *args, batch=batch, verify_input=verify_input, **kwargs
            )
        r = self.runner
        torch.cuda.synchronize()  # the persistent launches hold every CU: nothing of another stream may run beside them
        model_runner = executor.target_worker.model_runner
        pool = model_runner.token_to_kv_pool
        r.tables.bind_caches(pool)
        req = int(batch.req_pool_indices[0])
        self.ids.copy_(verify_input.draft_token.view(-1).to(torch.int32))
        self.positions.copy_(verify_input.positions.view(-1).to(torch.int64))
        prefix = int(self.positions[0])
        self.pages.fill(
            batch.req_to_token_pool.req_to_token[req],
            prefix,
            self.positions,
            batch.out_cache_loc,
            pool.full_to_swa_index_mapping,
        )
        for t in self.states.values():
            t.fill_(req)
        engram_lookback(self.model.model.engram_hasher.history, req, self.lookback)
        info = batch.sampling_info
        greedy = (
            bool(info.top_ks is not None and int(info.top_ks[0]) == 1)
            or float(info.temperatures[0]) == 0.0
        )
        temperature = 0.0 if greedy else float(info.temperatures[0])
        top_p = 1.0 if info.top_ps is None else float(info.top_ps[0])
        if self.steps < 2:
            bad = r.check_inputs(
                self.ids, self.positions, self.table_rows, self.states, self.lookback
            )
            if bad:
                logger.error(
                    "gfx1250 step check %d: the preparation launch's %s differ from their definition",
                    self.steps,
                    bad,
                )
            elif r.rank == 0:
                logger.info(
                    "gfx1250 step check %d: the preparation launch wrote the step's inputs as defined",
                    self.steps,
                )
        self.ev[0].record()
        r.step(
            self.ids,
            self.positions,
            self.table_rows,
            self.pages,
            self.states,
            self.lookback,
            [req],
            [temperature],
            [top_p],
        )
        self.ev[1].record()
        tokens, verdict = r.verify_outputs(1)
        hidden = r.hidden(ROWS).clone()
        # the first steps, and the first steps past the index's top-k (its FP4 keys select)
        layered = self.steps < LAYER_STEPS or (
            prefix > LONG_POSITION and self.long_steps < LAYER_STEPS
        )
        self.long_steps += prefix > LONG_POSITION
        if layered:
            swa_locs = pool.full_to_swa_index_mapping[batch.out_cache_loc].long()
            kernel_records = self._window_records(pool, swa_locs)
        torch.cuda.synchronize()
        host_ms = self.ev[0].elapsed_time(self.ev[1])
        out = orig(executor, *args, batch=batch, verify_input=verify_input, **kwargs)
        self._dump = None
        if layered:
            sglang_records = self._window_records(pool, swa_locs)
            self._compare_layers(kernel_records, sglang_records)
            if r.rank == 0 and os.environ.get(DUMP_ENV):
                self._dump = {
                    "ids": self.ids.cpu(),
                    "positions": self.positions.cpu(),
                    "lookback": self.lookback.cpu(),
                    "kernel_records": kernel_records.cpu(),
                    "sglang_records": sglang_records.cpu(),
                    "layer0_reference": self._ref0.cpu(),
                    "kernel_hidden": hidden.cpu(),
                    "kernel_tokens": tokens.cpu(),
                }
        self._compare(
            out.logits_output.next_token_logits,
            hidden,
            tokens,
            verdict,
            greedy,
            host_ms,
        )
        return out

    def _window_records(self, pool, swa_locs: torch.Tensor) -> torch.Tensor:
        """The step rows' sliding-window records of every target layer, decoded:
        ``[layers, rows, 512]`` fp32 (448 e4m3 dims times their 64-block's E8M0 scale,
        then the 64 RoPE dims)."""
        P = 1 << D.WBLK_SH
        page, off = swa_locs >> D.WBLK_SH, swa_locs & (P - 1)
        data_at = off[:, None] * D.REC + torch.arange(D.REC, device=off.device)
        scale_at = P * D.REC + off[:, None] * 8 + torch.arange(7, device=off.device)
        out = []
        for i in range(D.LAYERS):
            buf = pool.get_swa_raw_buffer(i)
            buf = buf.view(torch.uint8).view(buf.shape[0], -1)
            data = buf[page[:, None], data_at]
            codes = buf[page[:, None], scale_at].float()
            nope = data[:, : D.NOPE].contiguous().view(torch.float8_e4m3fn).float()
            nope = nope * torch.exp2(codes - 127).repeat_interleave(64, dim=1)
            rope = data[:, D.NOPE :].contiguous().view(torch.bfloat16).float()
            out.append(torch.cat([nope, rope], dim=1))
        return torch.stack(out)

    def _compare_layers(self, kernel: torch.Tensor, sglang: torch.Tensor) -> None:
        """Log each target layer's window-record cosine (kernel vs SGLang), the worst
        row's: layer i's record comes from the residual after layer i - 1."""
        cos = torch.nn.functional.cosine_similarity(kernel, sglang, dim=-1).min(-1)[0]
        n = D.NOPE
        parts = [  # layer 0's rows: NoPE dims and RoPE dims apart
            torch.nn.functional.cosine_similarity(
                kernel[0, :, a:b], sglang[0, :, a:b], dim=-1
            )
            for a, b in ((0, n), (n, kernel.shape[-1]))
        ]
        ref = self._ref0 = self._layer0_reference()
        self._sglang_layer0_linear()
        to_ref = [
            torch.nn.functional.cosine_similarity(x[0, :, a:b], ref[:, a:b], dim=-1)
            for x in (kernel, sglang)
            for a, b in ((0, n), (n, kernel.shape[-1]))
        ]
        if self.runner.rank == 0:
            logger.info(
                "gfx1250 step check %d: layer 0 window record cosine to a host reference by row: "
                "kernel NoPE %s, RoPE %s; SGLang NoPE %s, RoPE %s",
                self.steps + 1,
                *(" ".join(f"{c:.4f}" for c in t.tolist()) for t in to_ref),
            )
            logger.info(
                "gfx1250 step check %d: window record cosine by layer (worst row): %s",
                self.steps + 1,
                " ".join(f"{i}:{c:.4f}" for i, c in enumerate(cos.tolist())),
            )
            logger.info(
                "gfx1250 step check %d: layer 0 window record cosine by row, NoPE dims: %s; RoPE dims: %s",
                self.steps + 1,
                " ".join(f"{c:.4f}" for c in parts[0].tolist()),
                " ".join(f"{c:.4f}" for c in parts[1].tolist()),
            )

    def _layer0_reference(self) -> torch.Tensor:
        """Layer 0's sliding-window record of the step's rows in fp32 ``[rows, 512]``,
        computed on the host from the kernel's weight copies, unquantized. Every mHC
        stream holds the embedding at layer 0, so the attention input is
        ``attn_norm(embedding)`` whatever the mix; then wkv (MXFP8, dequantized),
        kv_norm, and RoPE on the last 64 dims (pairs of adjacent dims)."""
        t = self.runner.tables
        rows0, tentry, tail = t.keep[0][0], t.keep[2], t.keep[5]

        def rms(x, w):
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + D.RMS_EPS)
            return x * w.float()

        x = self._x0 = rms(tail["emb"][self.ids.long()].float(), tentry["anw"])
        w = rows0["wqkv"][D.Q_RANK :].view(torch.float8_e4m3fn).float()
        s = rows0["wqkv_s"][D.Q_RANK // 32 :].float()
        w = w * torch.exp2(s - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
        self._kv0_raw = x @ w.t()
        kv = self._kv0 = rms(self._kv0_raw, rows0["kvnw"])
        rope = t.ropes[0][self.positions.long()]  # [rows, 32 cos | 32 sin]
        cos, sin = rope[:, :32], rope[:, 32:]
        pe = kv[:, D.NOPE :].view(-1, 32, 2)
        re = pe[..., 0] * cos - pe[..., 1] * sin
        im = pe[..., 0] * sin + pe[..., 1] * cos
        return torch.cat([kv[:, : D.NOPE], torch.stack([re, im], -1).view(-1, 64)], 1)

    def _sglang_layer0_linear(self) -> None:
        """Log how SGLang's own layer-0 kv projection (its module, on the host
        reference's normed input) and kv_norm compare with the host reference's
        NoPE dims, and how SGLang holds that linear."""
        attn = self.model.model.layers[0].self_attn
        x = self._x0
        try:
            fused = bool(getattr(attn, "fuse_wqa_wkv", False))
            lin = attn.wqkv_a if fused else attn.wkv
            out = lin(x.to(torch.bfloat16))
            out = out[0] if isinstance(out, tuple) else out
            kv = out[..., D.Q_RANK :] if fused else out
            kv = attn.kv_norm(kv.contiguous()).float()
            cos = torch.nn.functional.cosine_similarity(
                kv[:, : D.NOPE], self._kv0[:, : D.NOPE], dim=-1
            )
            raw = torch.nn.functional.cosine_similarity(
                out[..., D.Q_RANK :].float() if fused else out.float(),
                self._kv0_raw,
                dim=-1,
            )
            qm = getattr(lin, "quant_method", None)
            how = {
                k: getattr(qm, k, None)
                for k in (
                    "use_mxfp8",
                    "convert_mxfp8_to_block",
                    "weight_block_size",
                    "block_fp8_as_mxfp8",
                )
            }
            fn = getattr(qm, "w8a8_block_fp8_linear", None) or getattr(
                qm, "w8a8_mxfp8_linear", None
            )
            how["linear"] = getattr(fn, "__name__", str(fn))
            how["weight"] = (tuple(lin.weight.shape), str(lin.weight.dtype))
            if self.runner.rank == 0:
                logger.info(
                    "gfx1250 step check %d: SGLang's layer 0 kv linear on the reference input: "
                    "cosine to the reference by row, before kv_norm %s, NoPE after kv_norm %s; fused %s, %s",
                    self.steps + 1,
                    " ".join(f"{c:.4f}" for c in raw.tolist()),
                    " ".join(f"{c:.4f}" for c in cos.tolist()),
                    fused,
                    how,
                )
        except Exception as err:  # a diagnostic: never stop the check
            if self.runner.rank == 0:
                logger.info(
                    "gfx1250 step check: SGLang's layer 0 kv linear not run: %s: %s",
                    type(err).__name__,
                    err,
                )

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """The kernel's hidden states through SGLang's LM head: full-vocab logits (an
        all-gather over the TP group)."""
        from sglang.srt.distributed.communication_op import (
            tensor_model_parallel_all_gather,
        )

        w = self.model.lm_head.weight
        local = torch.matmul(hidden.to(w.dtype), w.t()).float()
        return tensor_model_parallel_all_gather(local, dim=-1)

    def _compare(self, ref_logits, hidden, tokens, verdict, greedy, host_ms) -> None:
        mine = self._logits(hidden)[:, : ref_logits.shape[-1]]
        ref = ref_logits[:ROWS].float()
        err = (ref - mine).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)
        cos = torch.nn.functional.cosine_similarity(ref, mine, dim=-1)
        top_ref, top_mine = ref.argmax(-1), mine.argmax(-1)
        same = top_ref == top_mine
        if self._dump is not None:
            self._dump["kernel_logits"] = mine.cpu()
            self._dump["sglang_logits"] = ref.cpu()
            path = os.path.join(os.environ[DUMP_ENV], f"check_step{self.steps + 1}.pt")
            torch.save(self._dump, path)
            logger.info("gfx1250 step check %d: saved %s", self.steps + 1, path)
            self._dump = None
        self.steps += 1
        self.rows += ROWS
        self.top_same += int(same.sum())
        ids = self.ids.tolist()
        kernel_tokens = [t for t in tokens[0].tolist() if t >= 0]
        verify = ""
        if greedy:
            # SGLang's greedy verification of its own logits: the drafts while they are the argmax, then the argmax
            want = []
            for j in range(ROWS):
                want.append(int(top_ref[j]))
                if j + 1 >= ROWS or ids[j + 1] != want[-1]:
                    break
            agree = kernel_tokens == want
            self.greedy_steps += 1
            self.tokens_same += int(agree)
            verify = f", verified tokens {'agree' if agree else f'differ: kernel {kernel_tokens}, SGLang {want}'}"
        if self.runner.rank == 0:
            logger.info(
                "gfx1250 step check %d (position %d): logits rel err %s, cosine min %.5f; top token agrees on %d of %d "
                "rows%s; target launch %.3f ms (events), %.3f ms (stamps, previous launch); so far %d of %d rows, "
                "%d of %d greedy steps",
                self.steps,
                int(self.positions[0]),
                " ".join(f"{e:.4f}" for e in err.tolist()),
                float(cos.min()),
                int(same.sum()),
                ROWS,
                verify,
                host_ms,
                self.runner.last_ms,
                self.top_same,
                self.rows,
                self.tokens_same,
                self.greedy_steps,
            )


_CHECKER: list = []


def install(runner, model) -> None:
    """Once a process: every DSpark verify step of one request runs the kernel beside
    SGLang's (``Checker.run``)."""
    if _CHECKER:
        raise MonoUnsupported("the gfx1250 step check is already installed")
    import importlib

    from sgl_amd_mono.deepseek_v41.glue import route

    checker = Checker(runner, model)
    _CHECKER.append(checker)
    executor = importlib.import_module(VERIFY).TargetVerifyExecutor

    def wrapper(orig, self, *args, batch, verify_input, **kwargs):
        return checker.run(orig, self, batch, verify_input, *args, **kwargs)

    route(executor, "_forward_prepared_verify", wrapper)
    logger.info("gfx1250 step check: installed on %s._forward_prepared_verify", VERIFY)
