# MiniMax-M3.1-Flash monokernels on gfx950 and gfx942

`sgl_amd_mono/minimax_m31/` runs MiniMax-M3.1-Flash's steps at `--tp-size 4` through SGLang's monokernel
interface (RFC sgl-project/sglang#43949), with launches of its own on each of two ISAs. `spec.py` picks the ISA
once (`common/arch.py`): the gfx950 launch is `gfx950/`, the gfx942 launches are `gfx942/`, and neither side
imports the other. `ops/` and `serving/` are the plugin's full forward on MI350X, `--model-forward-backend mono`
(see the root README), which this page does not cover.

| | gfx950 (MI350X) | gfx942 (MI300X) |
| --- | --- | --- |
| checkpoint | `MiniMaxAI/MiniMax-M3.1-Flash` | its Quark MXFP4 export, `amd/MiniMax-M3.1-Flash-Quark-MXFP4` |
| routed steps | decode and DSpark target verify, 1 to 16 rows | DSpark target verify, 1 to 4 requests of 8 rows; the DSpark draft's steps, 1 to 4 requests of 7 rows; the draft's KV write |
| launches a step | one a sparse layer | verify: 61; draft: 6; KV write: 1 |
| numerics | a tolerance (`spec.NUMERICS`) | bitwise but for the order of the routed experts' sums, where SGLang runs them in a kernel of its own: a tolerance (`forward.STANDARD_PATH_BOUNDS`) |
| every other step | SGLang's forward | SGLang's forward |

## gfx950

A routed step runs `spec._Built.forward` in place of the model's forward. The embedding, the dense layers and
each sparse layer's input norm and attention stay SGLang's modules; the rest of a sparse layer is one launch
(`gfx950/ffn.py`), from the attention output (o_proj) through the attention's inter-card sum and residual add,
the post-attention norm, the router, the shared and the routed experts to the MoE's inter-card sum.

## gfx942

### What it serves

One setup (`gfx942/admission.py`): the Quark MXFP4 export on four cards with DSpark at a block of 7, as the
recipe in `test/e2e/minimax_m31_mi300x_server.py` starts it (`MODEL`, `ENV`, and `ARGS` for up to two requests at
a time or `ARGS_C2` for up to four), with `--enable-amd-monokernel`. The recipe is the TP4 low-latency cell of
InferenceX's MI355X recipe of the model, with the Quark export for the checkpoint. A verify request is 8 rows
(the bonus token and the block's 7 draft tokens) and a draft request 7; the launches take one to four requests,
so the widths are 8, 16, 24 and 32 rows for the target and 7, 14, 21 and 28 for the draft.

SGLang checks the spec's requirements (`admission.SERVER_ARGS`, `admission.ENV`,
`admission.ATTENTION_BACKENDS`), among them a bf16 KV cache, the triton attention backend, AITER's linears and
its custom all-reduce without the fused all-reduce and norm, every layer selecting its own blocks, and no
deterministic inference. `admission.config_reasons` adds what those cannot state: another checkpoint, another
text or sparse-attention config, another speculative algorithm or block size. A setup that fails any of them is
refused at startup on every rank, with every reason listed.

### A verify step

`gfx942/forward.py` is SGLang's forward a segment at a time. A layer has four segments: the front (the residual
add and input norm, the q | k | v | index projection, the per-head norms and RoPE, and the step's K, V and index
keys written to SGLang's caches), the block selection (each row's scores of its request's cached index keys and
its 16 best blocks), the sparse attention over those blocks, and the FFN (o_proj, its inter-card sum, the
residual add and post-attention norm, the router with the routed and the shared experts, or the dense MLP in
layers 0 to 2, and the output's inter-card sum). `forward.LAUNCHES` names what serving runs as launches: the
whole-layer launch with the step's two ends.

| launch | a step | what it runs |
| --- | ---: | --- |
| entry | 1 | the embeddings and their inter-card sum, layer 0's front and block selection |
| whole layer | 59 | a layer's sparse attention and FFN, then the next layer's front and block selection |
| last | 1 | layer 59's sparse attention and FFN, and the final norm |

The logits and the sampling stay SGLang's. A launch takes whole requests, a kernel a width, and a width is
launched only where every smaller one is served too: SGLang pads a step into the smallest captured graph that
holds it. An eager step and a step captured in a CUDA graph run the same launches on the same arguments.

### The DSpark draft

`gfx942/draft.py` is the draft's spec and forward. After SGLang's embedding a routed draft step is six launches
(`gfx942/draft_layer.py`): the entry (layer 0's input norm, q / k / v projection, per-head norm and RoPE) and one
for each of the five layers, from the block's window attention through o_proj, the dense MLP and the two
inter-card sums to the next layer's q / k / v, the last one to the final norm. The LM head, the Markov head and
the sampling stay SGLang's. Which steps are routed is their row count. The launches read SGLang's tensors by
address, so before them the host holds a routed step to what they read (dtypes, shapes, the caches the tables
were bound to); a step that fails runs SGLang's own forward, and the log says why. After a verify step, behind
SGLang's `fc` and its gather, one launch (`gfx942/draft_kv.py`) writes the committed rows' K / V of every draft
layer; it is checked against SGLang's ops at its first eager call on every rank, and SGLang's write stays where
a rank disagrees. The spec is registered in gfx942 processes only (`spec.py`), so on gfx950 the draft model keeps
SGLang's forward.

### Numerics

Every launch gives SGLang's bits for the same inputs: each stage repeats the arithmetic of the SGLang kernel it
stands for, operation for operation and in that kernel's order of summation (the modules under `gfx942/stages/`
name the kernel and the order). One case is stated apart in `spec.py`: where an input is not finite and SGLang's
result is a NaN, a launch's is a NaN in the same place, with another payload after the inter-card sum. All of
this holds against the SGLang the launches were written for: the unit tests pin the SGLang forwards they
reproduce by source digest, and check mode logs it when a launch is not SGLang's bits
(`monokernel check violation: ...`).

Three sums follow what is installed, not SGLang's source. Two are held at load: the sparse attention's, in the
order of the code Triton makes of SGLang's kernels, and the router's scores, in hipBLASLt's. At load every rank
runs probe steps of every width through a layer's launch and holds these two to SGLang's own ops
(`WholeLaunch.selfcheck`); where any rank finds a difference no rank runs a launch, every routed step is SGLang's
forward, and each rank's log says whose reason it was.

The third is the routed experts' two matrix products, which the launches add in the order of SGLang's W4A16 path
through triton_kernels. An SGLang that runs a batch of up to 64 rows of them in a kernel of its own
(`moe.w4a16_experts_gfx942`) adds the same products in another order, so against that SGLang a MoE layer's
FFN output is not its bit for bit. The gfx942 spec declares this
as a tolerance against SGLang's standard path (`forward.STANDARD_PATH_BOUNDS`: the relative L2 distance of a
layer's output and the least cosine of a row); where SGLang runs the experts on triton_kernels the launches are
its bit for bit. The draft's spec declares BITWISE. The kernel tests hold the experts to the triton_kernels
path's bytes. Check mode holds a launched layer twice: to SGLang's own modules with the experts on
triton_kernels, bit for bit, and, where SGLang's standard path is the other kernel, to that within the declared
bounds.

### The kernels

A launch is one persistent kernel a rank: a grid of workgroups (up to 304, one a compute unit of an MI300X) that
all stay resident and walk the launch's stages in order, each taking the tasks `stage_bases` places on it. A
stage hands its results on through tagged pairs (`gfx942/sync.py`), on the card or, at the inter-card sums,
between the ranks. A wait only points to an earlier stage and is bounded by the plugin's guard, so a rank that
stalls stops every rank. The build holds every compiled kernel to a resident workgroup's budget
(`layout.check_descriptor`, `layer.assert_resident`): at most 65,536 bytes of LDS, at most 256 registers, no
stack. The weights are read where SGLang holds them (`gfx942/weights.py`). Three tables are made once at build
and logged as weight copies: the RoPE table in bf16, as SGLang's own front converts its f32 one (128 MiB a rank),
and two tables over every bf16 value, torch's sigmoid for the router and the shared expert's SwiGLU gate factor.

Two test hooks, never set in serving. `SGLANG_AMD_MONO_CHECK=1`: an eager step first runs SGLang's own forward
on the same batch, and the log says whether the step's hidden states are its bits; for the target also, a layer
at a time, each launch's outputs and the cache rows it wrote, and for the draft the block's cache rows. A result
that is not SGLang's bits is logged once more as `monokernel check violation: ...`, the line a serving test greps.
The draft's KV write is held the same way at every step, a served step's too, so a server in check mode is not
one to take step times from. `SGLANG_AMD_MONO_FAULT_INJECT=rank:site:after` is the guard's: one rank stalls at one
wait.

## Files

| file | contents |
| --- | --- |
| `spec.py` | the specs of both ISAs: gfx950's refusals, build and forward; on gfx942 the spec built from `gfx942/` and the registration of the draft's |
| `gfx950/ffn.py`, `gfx950/runner.py`, `gfx950/sync.py`, `gfx950/a16w4.py`, `gfx950/a16w8.py`, `check.py` | gfx950: the FFN launch, its host side, its hand-offs, the MXFP4 and MXFP8 operands, check mode |
| `gfx942/admission.py` | what gfx942 serves: the widths, the requirements, each refusal |
| `gfx942/forward.py` | the target's forward, its hand-offs to the launches, the build at load, check mode |
| `gfx942/whole_layer.py`, `gfx942/whole_runner.py` | the whole-layer, entry and last-layer launches and their host side |
| `gfx942/layer.py`, `gfx942/runner.py` | the FFN segment's launch and its host side |
| `gfx942/layout.py` | the model's shapes at TP4, the grid, the scratch and the budget |
| `gfx942/stages/` | the stages the launches are made of: `entry`, `front`, `index` (the block selection), `sparse`, `seam` and `final` (the inter-card sums), `norm`, `router`, `experts`, `mlp`, `linear`, and the draft's `window` attention |
| `gfx942/fp8.py`, `gfx942/mxfp4.py` | SGLang's block-FP8 linear and the MXFP4 weights as MFMA operands |
| `gfx942/weights.py`, `gfx942/sync.py` | a rank's view of SGLang's loaded weights; the tagged hand-offs and their waits |
| `gfx942/draft.py`, `gfx942/draft_layer.py`, `gfx942/draft_kv.py`, `gfx942/draft_runner.py` | the DSpark draft: its spec and forward, the layer and entry launches, the KV write, their host side |

## Tests

| tests | run on | what they hold |
| --- | --- | --- |
| `test/unit/test_minimax_m31_*.py` | CPU | admission and each refusal, the forward against SGLang's own call for call, the weights, the buffers a launch is given, the layouts, the smallest keys compiled for gfx942 within the budget, the SGLang forwards by source digest |
| `test/kernels/test_minimax_m31_gfx942_judge.py`, `test/kernels/test_minimax_m31_gfx942_guard.py` | CPU | the verdict rules of the on-card checks, and of the guard bytes around the buffers a launch writes |
| `test/kernels/test_minimax_m31_gfx942_draft.py` | 4 MI300X | the draft's launches against SGLang's ops at every width, eager and replayed from a graph; a stall on one rank stops every rank |
| `test/kernels/test_minimax_m31_gfx942_four.py` | 1 and 4 MI300X | the on-card check on itself: SGLang's own ops pass every segment, eager and through a graph replayed over four steps, and a candidate with one defect is rejected |
| `test/kernels/test_minimax_m31_gfx942_launches.py` | 1 and 4 MI300X | the forward's launches, built as a server builds them, against SGLang's ops at every width, eager and replayed from a graph: a layer as its four launches (at one rank), one launch a layer (MoE and dense), the last layer with the model's norm and the step's entry, each against the launches it replaces; a launch's result shown wrong on purpose is rejected; a step whose first row is padding leaves the scratch bytes of that row's routed-expert products as they were filled (the FFN launch of the four, at one rank); a stall on one rank stops every rank |
| `test/e2e/test_minimax_m31_mi300x_server.py` | 4 MI300X | the server on the recipe: the routing line, every rank's build and its steps at every width, eager and captured, the draft's steps and KV write on their launches, chat GSM8K on the served widths and past the largest, check mode (every launch and every step SGLang's bits with its routed experts on triton_kernels, every MoE layer within the spec's bound of SGLang's standard path where that is its other kernel, no violation line), the same server without the flag and then with it (GSM8K by sgl-eval question by question; the same greedy tokens one request at a time where stock runs its routed experts on triton_kernels, the draft's accept length and the KL of the verify steps' tokens against the prefill path, both beside stock's), and the stop of every rank on a stalled wait |
| `test/kernels/minimax_m31/` | MI300X, by hand | the check programs: `check_gfx942.py` (a stage or a launch on one card), `gfx942_selfcheck.py` (that program on itself), `gfx942_four.py` (a segment at one rank or four), `gfx942_draft.py` (the draft at TP4), `gfx942_real.py` (the references on a server's tensors), `gfx942_mid_bound.py` (a padded first row in the FFN launch at one rank), and their inputs, references, verdicts and negatives |
| the `minimax_m31` entry's `kernel_tests` and `e2e_tests` in `scripts/ci/models.py` | MI350X | gfx950: the FFN launch against native ops, the `ops/` operators, and the server |

The on-card tests skip where there is no gfx942 GPU, and the CI's nodes are MI355X, so they are run by hand on
MI300X (`MONO_CI_QUICK_KERNELS=1` samples the widths; `MINIMAX_M31_FLASH_QUARK_MODEL_PATH` names the checkpoint's
directory for the draft's layers and for the server):

```bash
pytest test/unit/test_minimax_m31_*.py test/kernels/test_minimax_m31_gfx942_judge.py \
  test/kernels/test_minimax_m31_gfx942_guard.py
HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 MINIMAX_M31_FLASH_QUARK_MODEL_PATH=<the checkpoint's directory> \
  pytest test/kernels/test_minimax_m31_gfx942_draft.py test/kernels/test_minimax_m31_gfx942_four.py \
  test/kernels/test_minimax_m31_gfx942_launches.py
MINIMAX_M31_FLASH_QUARK_MODEL_PATH=<the checkpoint's directory> pytest test/e2e/test_minimax_m31_mi300x_server.py
```

The draft's stall test ends every rank with a deliberate GPU memory fault, twice, the launches' stall tests
(`TestMonoMinimaxM31Gfx942LaunchesStop`) eight times, and the serving test's `TestMonokernelFault` once: run them
on cards nothing else uses. Where the host pipes core dumps, give the container a core limit of one byte
(`--ulimit core=1`, not 0): a pipe is fed the dump whatever a limit of 0 says, and the draft's test and the
launches' stall tests fail before they start where they cannot set one byte.

## Provenance

The gfx942 block selection (`gfx942/stages/index.py`), the layout of `gfx942/stages/sparse.py` and the front
hand-off in `gfx942/forward.py` are adapted from sgl-project/sgl-amd-mono#138; the skeleton of the DSpark draft's
spec in `gfx942/draft.py` from sgl-project/sgl-amd-mono#140. Neither is merged; the files' headers name the
revisions. The kernels' arithmetic is written for gfx942 to SGLang's bits, the routed experts' to those of its
triton_kernels path.
