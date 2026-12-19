# Mistral Large 4 decode monokernel on gfx950

This document describes `sgl_amd_mono/mistral_large4/`. SGLang uses the folder through the monokernel interface of RFC
sgl-project/sglang#43949. The kernels are vLLM's Mistral Large 4 specialized decode (vllm-project/vllm#64534) with the
fused indexer, local top-k, expert-down and TP8 commits of Vorapol (GitHub vorapolsiloai), at
[vorapolsiloai/vllm b55d7c2617](https://github.com/vorapolsiloai/vllm/commit/b55d7c2617). vLLM adapted the kernel in
part from ROCm/ATOM's mono decode kernel.

## 1. Scope

| | `spec.py` |
| --- | --- |
| model class | `PixtralForConditionalGeneration` (model type `pixtral`), with the `mistral_large_4` text model |
| checkpoint | `amd/Mistral-Large-4-1T-A52B-Quark-MXFP4`: MXFP4 routed experts, block-FP8 attention, dense and shared-expert matrices |
| SGLang | the Mistral Large 4 model of sgl-project/sglang#47271, and #53101 for this checkpoint on gfx950. Until they merge, the spec refuses the model and names them. |
| GPU and TP | gfx950 on MI355X, TP 4 and 8 |
| SGLang steps | decode |
| widths | 1, 2 and 4 rows. A step of 3 rows runs at width 4 with one pad row. vLLM serves the same widths: an 8-row launch is correct but slower than SGLang's layers. |
| launches per step | 71 on each rank, one for each MoE decoder layer 1 to 71 |
| other steps | SGLang's forward runs prefill, extend, mixed steps and decode steps wider than 4 |

One launch runs a whole MoE decoder layer for this rank's TP shard: the input RMSNorm, the latent and query projections
with SSMax and RoPE, the latent and index-key cache writes, the DSA indexer (its projections, scores and exact top-2048),
the sparse MLA, `o_proj` and its TP reduce, the post-attention RMSNorm, the softmax top-4 router, the shared and routed
MXFP4 experts and the MoE TP reduce. The embedding, the dense layer 0, the final norm and the logits run SGLang's modules.

| file | contents |
| --- | --- |
| `spec.py` | the `MonoSpec`, its refusal reasons, the build and the forward `_Built.forward` |
| `runner.py` | `Ml4Runner`: the step tables, the peer buffer, the scratch and one launch per layer, over SGLang's caches |
| `weights.py` | each MoE layer's kernel arguments from SGLang's loaded modules, with the requantized copies |
| `gfx950/mono/`, `gfx950/runtime/variants.py` | vLLM's kernel package, vendored. Each file names its origin in its header. The import prefix and the build key (`mono/kernel.py`) change, and the parts the decode path never reaches are left out: vLLM's runner class (`Ml4MonoKernel`; `runner.py` takes its place), its TP agreements, `PeerBuffer` and the step fence (`step_begin`), the device sync helpers (`common/device/sync.py`), and the trace, plan-layout and build-key helpers (`common/plan/{trace,layout,build_key}.py`). |
| `gfx950/sources.py` | the sources digest for each layer kind's copy of the kernel package |

## 2. Server flags

| flag | why |
| --- | --- |
| `--enable-amd-monokernel` | turns the monokernels on |
| `--dtype bfloat16` | the kernels take bf16 activations; SGLang resolves `auto` to fp16 for Mistral's native config |
| `--json-model-override-args '{"text_config": {"index_apply_hadamard": false}}'` | the kernels write and score unrotated index keys, as vLLM does; SGLang's indexer rotates them by default |
| `--context-length 262144` (TP8) | see below |

The kernels' DSA top-k is built for the server's whole context. At TP4 the indexer runs with context parallelism. At
TP8 it does not, so each decode step pays one 16384-key selection leaf per 16384 keys of capacity, whatever the
request's real context. At SGLang's default context of 1M tokens, the indexer layers run about 1.4x slower than at
262144, vLLM's deployment context. The spec therefore refuses a context above 262144 at TP8.

## 3. Weights and numerics

The routed experts are read in place: SGLang's AITER-shuffled MXFP4 storage is the kernels' layout. The other matrices
are copied once at startup, 4.2 GiB a rank at TP4 and 2.8 GiB at TP8, and the copy is logged:

- `kv_a_proj_with_mqa`, W_UK / W_UV and the indexer's `wk` are bf16 in the checkpoint and are requantized to e4m3 with
  128-row block scales, as vLLM does;
- the shared expert is requantized from block FP8 to MXFP4, as vLLM does;
- the block-FP8 `q_proj`, `o_proj` and indexer `wq_b` are unshuffled from AITER's layout, which is lossless.

The numerics therefore differ from SGLang's layers. Against SGLang's layer on the checkpoint at TP4, the per-layer output
cosine is 0.992 to 0.998. The router's top-4 differs only at near-ties.

## 4. Limits

- Only decode steps of 1 to 4 rows run the kernels, so the gain is at low concurrency.
- The copied weights take 4.2 GiB a rank at TP4 and 2.8 GiB at TP8 from the KV cache.
- The routing overrides `SGLANG_SIMULATE_UNIFORM_EXPERTS` and `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS`, HiSparse and the
  expert distribution recorder are refused.

## 5. Tests

| file | contents |
| --- | --- |
| `test/unit/test_mistral_large4_spec.py` | CPU tests of the registry entry, the config and context refusals, the layer kinds, the FP8 unshuffle, each layer kind's sources digest and the layer kind in the build key |
| `test/e2e/mistral_large4_server.py` | the server flags at TP4 (`ARGS`) and TP8 (`TP8_ARGS`), without `--enable-amd-monokernel` |

Kernel tests (each launch against SGLang's reference ops at TP4 and TP8 and every width) and a serving test are not
written yet. SGLang's main does not serve the model yet, so CI runs the unit tests only (`scripts/ci/models.py`,
marked blocked until sgl-project/sglang#47271 and #53101 merge).
