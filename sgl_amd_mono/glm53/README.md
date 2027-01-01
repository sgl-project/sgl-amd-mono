# GLM-5.3 monokernels on gfx950 and gfx942

`sgl_amd_mono/glm53/` runs GLM-5.3's decode and MTP verify steps of up to 16 rows (12 at TP 4) on MI355X (gfx950),
at TP 4 or 8 (and up to 12 target verify rows at TP 2 with A4W4, see [Widths by TP size](#widths-by-tp-size)),
through SGLang's monokernel interface (RFC sgl-project/sglang#43949). Each of the 78 decoder layers is one launch, and the final norm, LM head
and logits all-gather are one more (the tail). The NextN draft's steps run on the same launches. SGLang's forward
runs prefill, extend and the steps wider than the TP size's widths.

With HiCache (`--enable-hierarchical-cache`) the launches read and write SGLang's device DSA pool as without it, and
each launch takes its layer's caches from the pool's getters, which wait for HiCache's load of that layer. The other
KV offloads (LMCache, FlexKV, the decode side's offload) keep SGLang's forward.

On MI300X (gfx942) the launches run at TP8 and up to 16 rows: see [gfx942](#gfx942-mi300x).

## Files

| file | contents |
| --- | --- |
| `config.py` | `HF_CONFIG`, the GLM-5.3 config values the kernel builds in |
| `target.py` | the ISA directory this process's launches are built from (`ISA`) and its modules (`isa_module`) |
| `spec.py` | the spec, its refusal reasons, the build, the forward and the check bounds `NUMERICS` |
| `draft.py` | the spec and forward of the NextN (MTP) draft |
| `check.py` | check mode (`SGLANG_AMD_MONO_CHECK=1`): each launch against SGLang's layer on the same input |
| `tables.py` | a step's row tables and the draft's top-k seed |
| `gfx950/kernel.py` | the FlyDSL layer launch and the tail |
| `gfx950/runner.py` | the build key `Glm53Build`, the runtimes and the per-layer ops |
| `gfx950/weights.py` | the tensors a launch reads, from SGLang's loaded modules |
| `gfx950/layout.py`, `config.py`, `tiles.py`, `packing.py` | shapes, scratch layout, CTA schedule and weight packing |
| `gfx950/admission.py` | what gfx950 serves and refuses: the widths and TP sizes, the checkpoint and layer reasons. `spec.py` takes them from the ISA's directory |
| `gfx942/forward.py` | gfx942's build and forward: every layer a launch, layer 0 from the step's tokens or from SGLang's embedding rows |
| `gfx942/` | the gfx950 files ported to gfx942 (the instructions it lacks come from `common/ops.py`; `isa.py` has what only this kernel does there), and `admission.py`: what gfx942 serves and refuses, under the names of gfx950's |

Tests: `test/unit/test_glm53_*.py` (CPU), `test/kernels/test_glm53_kernels.py` with the scripts in
`test/kernels/glm53/` (8 GPUs, random weights; TP 2, 4 and 8), and `test/e2e/test_glm53_server.py` (the server at TP 8
on the checkpoint `GLM_53_MODEL_PATH` names). `test/e2e/glm53_server.py`'s `TP2_ARGS` is the CI's TP 2 server
(`scripts/ci/models.py`, `glm53_mxfp4_tp2`).

## Checkpoints

| module | `zai-org/GLM-5.3` | `amd/GLM-5.3-Quark-MXFP4-AttnFP8` | `amd/GLM-5.2-MXFP4` |
| --- | --- | --- | --- |
| attention and indexer linears | FP8 (128 x 128 blocks) | FP8 (128 x 128 blocks) | bf16, copied once at startup |
| dense MLPs (layers 0 to 2) | FP8 | MXFP4 | bf16, copied once at startup |
| routed and shared experts | FP8 | MXFP4 | MXFP4 |

`Glm53Build.mxfp4` selects the MLP format. FP8 MLPs quantize their activations to FP8 per 128 values. MXFP4 MLPs
quantize them to MXFP4 (one E8M0 scale per 32 values) and run FP4 x FP4 MFMAs; the quantization equals SGLang's
bitwise (AITER `fused_moe` per_1x32 for the experts, Triton `dynamic_mxfp4_quant` for the dense MLPs).

`amd/GLM-5.2-MXFP4` has GLM-5.3's architecture, so the same launches serve it, but its Quark checkpoint keeps only the
routed and shared experts in MXFP4 and every other matrix in bf16. `Glm53Build.native_fp4` runs those experts against
MXFP8 rows on the FP4 MFMA (AITER's A4W4 weights in ATOM's addressing) instead of the MXFP4 rows above, which is why
the two forms cannot share a launch: the kernel asserts `act_fp4` and `atom_experts` apart. The bf16 matrices have no
launch path, so `weights.py` copies each one to 128 x 128 block FP8 at build, about 2.7 GiB a rank, and records it in
`copies` for the startup log. In check mode this makes the launch and SGLang's forward read different weights on the
dense layers and on the draft's entry, so `check.dense` takes SGLang's per-128 FP8 MLP on that copy as its stock side
and `NUMERICS` carries the wider `draft.eh.rel`.

## Widths by TP size

A step of S rows runs at the smallest built width of at least S rows (`spec.TP_WIDTHS`, `tp_widths`); a step wider
than the largest runs SGLang's forward. SGLang routes steps of 1 to 16 rows at every TP size (the spec's
`DeviceLimits` widths are not per TP size), so its startup lines list all of them; the build logs the widths it built
and the routed steps that fall back.

| TP | heads a rank | widths | decode, no MTP | MTP (3 steps, 4 draft tokens) |
| --- | --- | --- | --- | --- |
| 8 | 8 | 2, 4, 8, 12, 16 | concurrency 1 to 16 | 1 to 4 requests (4 to 16 verify rows) |
| 4 | 16 | 2, 4, 8, 12 | concurrency 1 to 12 | 1 to 3 requests (4 to 12 verify rows) |
| 2 | 32 | 4 (A4W4 MTP target: 4, 8, 12) | concurrency 1 to 4 | A4W4: 1 to 3 requests; other layouts: 1 request |

At TP 4 a rank has 16 attention heads, and a 16-row launch's LDS arena outgrows the 160 KiB a workgroup has, so
`spec.TP_WIDTHS` caps TP 4 at 12 rows. Up to 8 rows a launch's arena stays within 128 KiB. GLM-5.2's MXFP4 experts on
MXFP8 rows (the FP4 MFMA, `native_fp4`) launch up to 12 rows at either TP size (`spec.NATIVE_FP4_ROWS`): a wider step
(100K keys) is no faster than SGLang's path.

The NextN draft runs its extends of whole requests on the launches as the target runs its verify steps: an extend of
rows that are not a width runs at the next one, with pad rows, and one past the TP size's cap runs SGLang's forward.
It runs its decode steps of up to 4 rows on the launches; a draft decode step of 5 or more rows runs SGLang's forward.

On the A4W4 `amd/GLM-5.3-Quark-MXFP4-AttnFP8` checkpoint at TP 2,
four configured draft tokens use widths 4, 8, and 12 for one, two, and three
requests. Six configured draft tokens use width 8 (two pad rows) for one request
and width 12 for two. Wider batches use stock target verification; one 12-token
chain is not supported. Ordinary TP 2 decode and GLM-5.2 launches are unchanged.

The wide TP 2 target kernels tile the output projection and the LM head over rows and accumulate expert-down
products directly to stay within 128 KiB of LDS. At TP 2, NextN retains its width-4 launches:
its extends wider than four rows use stock SGLang.

For six draft tokens at up to two concurrent requests, add these flags to the TP 2 recipe:

```text
--enable-amd-monokernel --speculative-algorithm EAGLE
--speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6
--max-running-requests 2 --cuda-graph-max-bs-decode 2
```

For four draft tokens at up to three concurrent requests, use `--speculative-num-steps 3`,
`--speculative-num-draft-tokens 4`, `--max-running-requests 3`, and
`--cuda-graph-max-bs-decode 3` with the same recipe.

For a TP 2 synthetic index-layer timing at about 8K context, use
`torchrun --nproc-per-node=2 test/kernels/glm53/time_layers.py --kind index --rows 8,12 --mxfp4 --verify-tokens 6`.
The TP 2 MTP servers are `test/e2e/glm53_tp2_mtp_server.py` (`ARGS` for four draft tokens, `ARGS_MTP6` for six),
and `test/e2e/test_glm53_tp2_mtp_server.py`, the `glm53_mxfp4_tp2` CI job's `server-tests`, checks both ranks' routing,
graph replay at each supported batch size and at the first batch above each MTP configuration's limit, decode against
prefill (KL), and each covered layer in check mode.

Long prompts at TP 2 also need two prefill fixes outside this package: one 131072-token chunk (the e2e recipe's
`--chunked-prefill-size`) passes 2^31 elements in two Triton kernels' int32 offsets above 116,508 tokens at 32 heads a
rank. sgl-project/sglang#50870 (merged) fixes the sparse MLA kernels; ROCm/aiter#7952 fixes AITER's
`fused_qk_rope_cat_and_cache_mla`, which faults without it.

## gfx942 (MI300X)

`spec.py` takes its kernels from the ISA directory of the process's target (`sgl_amd_mono.glm53.target.ISA`), and its
`devices` lists that ISA alone. On gfx942:

| | gfx942 |
| --- | --- |
| launches | every layer and the tail: the dense layers 0 to 2 and the 18 MoE layers that run their own indexer (every fourth from 6), and the 57 MoE layers that reuse the previous layer's top-k |
| SGLang's own ops in a step | none between the step's tokens and the logits: layer 0 starts from the tokens, as on gfx950, and reads SGLang's embedding rows in place. Where its launch cannot read them (`admission.embed_reasons`, logged at startup), the embedding and its all-reduce, and layer 0 is a dense launch on their rows, which gives the same bits |
| widths | 2, 4, 8, 12, 16: decode steps of 1 to 16 rows, MTP verify steps of 1 to 4 requests (4 draft tokens) |
| TP size, checkpoint | 8; `zai-org/GLM-5.3` (FP8, FNUZ as SGLang holds it there), bf16 or FP8 MLA cache |
| NextN draft | SGLang's forward: the launches take the target's decode and verify steps, and the startup log says so (`draft.py`) |

A step is one run of 78 launches and the tail (`gfx942/forward.py`'s `Built`), after SGLang's embedding, settled (`fold`),
where layer 0 does not start from the tokens. A step past 16 rows runs SGLang's forward.

A workgroup's 64 KB of LDS hold a launch of up to 8 rows with every row's FP8 activation staged for the MoE's
MFMAs. At 12 and 16 rows they do not, so there a workgroup stages half of each row's K: a pair of workgroups runs a
pair of an expert's up/gate tiles, one each half of K, and the second adds its sums to the first's in the order one
workgroup adds them at 8 rows (`gfx942/layout.COMPACT_ROWS`); down keeps its products in memory instead of LDS. An
expert's weights are still read once a step, and a row's sums do not depend on the launch's other rows. At 16 rows a
launch that runs an indexer packs its arena: the up/gate's first picks share the reduction region, and the MoE's
route weights the keys region. The MoE layer's needs that to fit; the dense layers' would fit without and take the
same layout.

The tail stages 4 rows' normed activations at a time. At 8 rows a workgroup stages half of each row's K and a tile's
two halves run on two workgroups, so the LM head is read once. At 12 and 16 rows the tail runs its tiles once for
each 4 rows, reading the LM head 3 and 4 times, and its code keeps values on the stack: the only launches whose code
does (`test/kernels/glm53_gfx942/launch_budget.py`, `STACK_USES`).

A launch that runs the indexer shares SGLang's index key cache: the keys SGLang's prefill wrote, and the keys it
writes for SGLang's later steps. On gfx942 SGLang's indexer caches a key as FNUZ bytes over a power-of-two scale,
`2^ceil(log2(max(amax, 1e-4) / 240))` (AITER's `indexer_k_quant_and_cache`), LayerNorm'd, rotated and
Hadamard-transformed, in 64-token pages of 16 x 16 tiles; the launch writes the same (`config.INDEX_KEY_MAX`). A row
of up to 1M keys selects its top-k on up to 128 workgroups, 8,192 keys each (gfx950: 64 of 16,384), which is what
fits the LDS.

From 4 rows such a launch splits its rows among the ranks (`gfx942/layout.index_row_rank`): row `s` is scored and its
top-k selected on rank `s % 8` alone, where every rank used to score and select every row to the same bits. A rank
has one row of a step of up to 8 rows and two of a 12- or 16-row step, and a request's consecutive verify rows fall
to different ranks. Every rank still writes every row's index key to its own cache, and scores the keys a step
writes from its own copies of them. The row's rank pushes the row's list to the other ranks (the peer buffer's
`lists`), which copy it into their own selection and the step's top-k, so split attention and the layers that reuse
the top-k read every row on every rank where they read it before, and the lists are the bits they were. A 2-row
launch keeps every row on every rank: a rank would still read a row's keys, and a lone row would only wait for its
list.

The NextN draft's steps are not launches on gfx942. Its draft extend and its draft decode steps run SGLang's
forward, which takes the verify step's hidden states from SGLang's logits processor (the tail's final-norm rows, as
SGLang's own forward hands them over) and selects the chain's seed itself. `draft.py` builds no NextN launch there
and leaves the draft's forward as it is, and the startup log says "the MTP draft runs SGLang's path".

`gfx942/admission.py` holds what gfx942 refuses at startup on top of the checks both ISAs share: another checkpoint
than the FP8 block-128 one, `--dcp-size`, a context length past 1,048,576 (128 slices of 8,192 keys: a larger slice
does not fit the LDS), tensors of a layer which the kernel cannot read in place, and an index key cache a launch
cannot share: one that is not in 64-token pages of 16 x 16 tiles (AITER's preshuffled paged MQA is off), or whose
keys SGLang's indexer caches another way (`admission.index_cache_reason`). In check mode a layer is compared with
SGLang's layer on the same rows (and, for a layer that reuses one, the same top-k). The check reads FP8 as the ISA's
launches write it (`check._fp8`): FNUZ with a maximum of 224 on gfx942.

### Numerics on gfx942

`spec.NUMERICS` is one set of bounds for both ISAs, and the measurements its comments cite are gfx950's serving
check (check mode in a served model). gfx942 changes the arithmetic of a launch on purpose in four places: a K 32
bf16 product is two K 16 MFMAs and a K 128 FP8 x FP8 product four K 32 ones (another order of the sum); FP8 is FNUZ,
quantized with a maximum of 224 (the bytes of OCP E4M3 with 448: the dequantized values are the same f32); an index
key is cached as SGLang's gfx942 writer caches it (FNUZ over a power-of-two scale from 240, the key rounded to bf16
first); and an FP8 MLA cache row is cast as SGLang's gfx942 writer casts it. The reference changes too: SGLang's
indexer on gfx942 is not the gfx950 fused one. What each bound stands on there:

| bound | value | on gfx942 | kernel checks on 8 x MI300X (random weights, TP8) | serving check on 8 x MI300X |
| --- | --- | --- | --- | --- |
| `layer.topk_exact` | 0 | taken over: the keys of the exact top-k of the launch's own scores that a row's list lacks are counted, on either ISA. Where a launch splits its rows among the ranks a row's scores are its rank's: every rank counts its rows and rank 0 reports the most (`check.scored_rows`), as for `layer.topk_own` | a row's list is the exact top-k of the launch's own scores in 840 of 840 checks (`check_topk.py`) | 0 |
| `layer.topk_own` | 0 | gfx942's own count, on the launch's own scores: the check poisons the cached scales of the keys a step writes, and a key of its step a row scored through one counts, whether the row selects it or not (a key whose sum is 0 or NaN does not show). The count gfx950 keeps, the keys of the step SGLang selects that a row lacks, named keys here that the launch had scored from its row: at 108K keys they sat at the threshold of the two selections, in 16 of 4,351 checks on 8 x MI300X. gfx950's count is not changed here and was not measured again | a launch scores its step's keys from its rows while their cached scales are poisoned, against an f64 reference (`check_topk.py`) | 0 |
| `layer.index.cosine` | 0.999 | needs gfx942's own measurement: other bytes and scales than gfx950's keys | a cached key against the f32 key: cosine 0.99942 and up over 756 keys; against AITER's writer on the same bf16 key: the same scales, and the same bytes but for one byte a quantization step apart in two of the 30 checks (`check_index_key.py`) | 0.99989 (0.99976) |
| `layer.kv.cosine` | 0.995 | needs gfx942's own measurement: the FNUZ cast and the K-split products | none against SGLang's layer; the cast alone is SGLang's writer's byte for every bf16 value (`test_glm53_gfx942_isa.py`) | 0.99894 |
| `layer.streams.cosine` | 0.95 | needs gfx942's own measurement: the order of every MFMA sum differs | none against SGLang's layer (the kernel checks have no SGLang layer) | 0.9888 (0.9881) |
| `dense.mid.rel`, `dense.x.rel` | 1.7e-4, 2.8e-2 | taken over as gross bounds; gfx942's maxima to be cited beside gfx950's | 5.2e-7, 4.1e-3 (`check_layer.py --check-dense`; a down scale x2 on one rank reads 0.125 for the second, a gate \| up scale x2 3.4 for the first) | 6.3e-7 (6.4e-7), 9.8e-3 |
| `dense.excess_sym.rel` (gfx950: `dense.excess.rel`) | 0.11 | gfx942's own reading under gfx950's bound, a gross one here: the check reads SGLang's MLP output off the bf16 stream the residual add writes, as it reads the launch's (`admission.STOCK_OFF_THE_STREAM`). Read as on gfx950, with SGLang's MLP's own output, the launch's side alone carries the stream's rounding: 0.114 on one decode step of one row, and 0.070 at most in the other 6,290 checks of 12 runs on 8 x MI300X (0.065 from 4 rows up). gfx950's reading is not changed here and was not measured again | read as on gfx950, which `check_layer.py --check-dense` keeps: 0.024 at most on 2 to 16 live rows, and on the one live row of a 2-row launch 0.085 with the bf16 MLA cache and -0.008 with the FP8 one; on 2 GPUs, 2026-12-23: 0.030 (a down or gate \| up scale x2 fails it) | 0.050 in the run's 381 checks, on steps of 3 to 16 rows (96 of them on the bf16 MLA cache); earlier, 0.042 in the 1,053 checks of four runs on steps of 2, 3, 4, 6 and 8 rows (57 of them on the bf16 MLA cache) |
| `dense.excess_sym_1row.rel` | 0.22 | gfx942's own: the same ratio on a step of one row, where it is taken over that row alone. Its deviation follows one over the root of the rows where they differ (layer 0: 0.031 on one row, 0.019 on two, 0.016 on four, 0.011 on eight), so 0.22 on one row is as many deviations as 0.11 on four. The rows of near-identical requests narrow it less: in the decode steps of the server test's check mode, whose batches are one prompt under different record numbers, 0.031 on three rows and 0.019 on eight (12 and 15 steps of two runs). Held to 0.11, one of the 2,712 checks of a run of one-row steps read 0.113 | on one live row, in a build that printed this reading (2 GPUs, 2026-12-23): -0.058; 0.77 with the dense layers' FP8 activations a mantissa bit short, 10 and 38 with a down or gate \| up scale x2 on one rank | 0.064 in the run's 69 checks, on decode steps of one row; earlier, 0.113 in the 2,781 checks of two runs on steps of one row (0.090 the next; the FP8 MLA cache, positions to 353) |
| `dense.mlp_in.rel`, `dense.attn.rel` | 0.09, 0.15 | needs gfx942's own measurement: they hold SGLang's attention on its own top-k | none | 0.018, 0.053 |
| `dense.attn_long.rel` | 0.19 | taken over: `dense.attn.rel` on the rows of a step past `check.LONG_KEYS` (16,384) keys, where it follows how many of its top-k keys the launch and SGLang pick apart. The bound stands on GLM-5.2's CI jobs (0.152 at 102K keys) | none | 0.075 in the run's 45 checks, on decode steps of 1, 3, 8, 12 and 16 rows of 18K to 108K keys; earlier, 0.104 at most in the 3,690 checks of 11 runs on rows past that many keys (to 108K keys; steps of 1, 3, 4 and 8 rows), read as `dense.attn.rel` by builds from before the split, in which a step's rows were all on one side of it |
| `head.logits.rel`, `head.logits_vs_fp32.rel` | 1.7e-3, 7.5e-3 | needs gfx942's own measurement: the tail's products are K-split | 4.1e-5 against a torch tail and 2.4e-3 against an f32 one (`check_layer.py --check-head`; the final norm x1.01 reads 9.2e-3 for the second) | 3.0e-4 (3.4e-4), 2.4e-3 |

The `nextn.*` and `draft.*` bounds of `spec.NUMERICS` are gfx950's alone: on gfx942 the draft runs SGLang's forward.

The kernel checks' column is one run of `test/kernels/test_glm53_gfx942_kernels.py` on 8 x MI300X (TP8, random
weights, 2026-12-31): each number is the worst of that run's checks at 2, 4, 8, 12 and 16 rows. What a cell dates is
from an earlier build on 2 GPUs, a TP8 shard each.

The serving check's column is the server test's check mode (`TestMonokernelCheck` in
`test/e2e/test_glm53_mi300x_server.py`) on 8 x MI300X (TP8, SGLang `2b9bb09cff`): each cell is the worst value of one
run of its five cases, which is 12,300 checks without a violation. They are decode steps of 1, 3, 8, 9, 12, 13 and 16
rows and MTP verify steps of 4, 6, 8, 12 and 16 rows (4 draft tokens, and 6 in one case, on steps of 6 and 12 rows;
the FP8 MLA cache, and the bf16 one in one case), at positions to about 2,400 and, in one case's decode steps, on 18K
to 108K keys. A value in parentheses is a worse one that earlier builds read (the FP8 MLA cache, MTP with 4 draft
tokens, SGLang `7ee124b527`) in two runs of one greedy prompt, alone and in groups of 2 and 3 for 64 new tokens with a
sampled segment after it, and alone and as a pair for 128 new tokens: verify steps of 4 and 8 rows, from position 6 to
about 210. What a cell calls earlier is from earlier builds too, in the runs the cell names. The measurements
`spec.NUMERICS` cites for gfx950 are from 1K to 8K positions and from 108K keys, so the two are not like for like:
`dense.attn.rel` is 0.053 at the worst here and 0.020 at the median.

### A row's bits and the launch's width

From 4 rows on a row's output does not depend on the width of the launch it runs in: a wider step's rows are the
bits of 4-row launches on the same rows, the order of each row's top-k list included
(`test_glm53_gfx942_kernels.py`). A 2-row launch differs in two ways:

- **Its top-k select holds fewer candidates.** The radix select stops at the first level where the keys of the
  threshold's bucket fit the launch's candidates, and the level it stops at orders a row's list. Every launch of 4
  rows or more holds 4,096 (`SEL_CAP` in `gfx942/kernel.py`: an 8-row launch's own region would hold 4,405 or 4,533,
  and it is capped at a 4-row launch's); a 2-row launch's region holds 3,856. A row whose bucket holds 3,857 to
  4,096 keys is listed in another order by a 2-row launch than by a wider one: the same keys, and, since the sparse
  attention quantizes the selected keys tile by tile in list order, an output that differs by about the attention's
  quantization error. A row of up to 3,856 keys cannot be such a row.
- **Its MoE sums the down products in another grouping.** A launch of up to 4 rows sums them on the four waves of a
  row group, 18 (row, expert, K) units a row at TP8: one wave's at 4 rows, added in order, and two waves' at 2 rows,
  9 each, whose sums are then added. The products are the same; a few bf16 outputs differ in their last bits.

A server with MTP runs no 2-row launch, its target's verify steps being 4 rows or more: a 2-row launch is a decode
step of one or two requests of a server without MTP.

Tests: `test/unit/test_glm53_gfx942_*.py` (CPU; the budget test compiles, for gfx942 without a GPU, the tightest launch
of each kind up to 8 rows and each kind's launches at 12 and 16 rows), `test/unit/test_glm53_forward_drift.py` (the
digests of the SGLang forward `gfx942/forward.py` reproduces), and
`test/kernels/test_glm53_gfx942_compile.py` (every launch compiled for gfx942, without a GPU, in minutes: run it with
a change to the gfx942 kernel, `common/ops.py` or the FlyDSL release).

The CI's nodes are gfx950, so the tests that need MI300X are skipped there and are run by hand, their results
attached to the PR:

```bash
# 8 GPUs (on 2 to 7, each rank holds a TP8 shard: a check of the code, not of TP8), random weights
HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 python3 -m pytest -v test/kernels/test_glm53_gfx942_kernels.py
# 2 to 8 GPUs: a stalled rank stops every rank of a launch that splits its rows (a rank stops on a deliberate GPU fault)
HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 python3 -m pytest -v test/kernels/test_glm53_gfx942_stop.py
# one GPU: the helpers a launch takes from gfx942/isa.py and common/ops.py
python3 -m pytest -v test/kernels/test_glm53_gfx942_isa.py test/kernels/test_common_gfx942.py
# 8 GPUs and the checkpoint GLM_53_MODEL_PATH names: the server of test/e2e/glm53_mi300x_server.py
python3 -m pytest -v test/e2e/test_glm53_mi300x_server.py
```

`test_glm53_gfx942_kernels.py` runs the scripts in `test/kernels/glm53_gfx942/` as `test_glm53_kernels.py` runs
gfx950's, and what gfx942 alone has: a MoE launch's attention and MLP against f32 references, the index keys against
SGLang's writer, a row past 64 slices of 8,192 keys, and cached keys with FNUZ's NaN byte.
