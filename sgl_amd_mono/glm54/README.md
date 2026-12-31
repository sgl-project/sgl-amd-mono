# GLM-5.4 monokernels on gfx950

`sgl_amd_mono/glm54/` runs GLM-5.4's (GLM LoopLM) decode and MTP verify steps of up to 12 rows on MI350X and MI355X
(gfx950) at TP 4, through SGLang's monokernel interface (RFC sgl-project/sglang#43949). The model has 78 layers of
weights and runs layers 26 to 53 twice, so a step has 106 passes. Each pass is one launch of GLM-5.3's layer kernel
([`glm53/gfx950/kernel.py`](../glm53/README.md)), and the final norm, LM head and logits all-gather are one more. The
NextN draft's steps run on the same launches. SGLang's forward runs prefill and every step of more than 12 rows.

GLM-5.4 is not in SGLang's main yet. This package is tested on SGLang's ROCm image for the model
(`lmsysorg/sglang-rocm:glm-5.4`). Upstream it needs sgl-project/sglang#60922 and the two-bank attention on ROCm, which
is in the draft sgl-project/sglang#63022.

That image has FlyDSL 0.5.0, and this package needs 0.6.0 or newer (`common/precompile.py`). Install it before the server
starts:

```bash
PIP_CONSTRAINT= pip install --no-deps flydsl==0.6.0
```

pip then warns that the image's AITER asks for 0.5.0.

## Checkpoint

`OneNexus/GLM-5.4-MXFP4`, whose routed experts are MXFP4 and whose other matrices are bf16. The spec refuses the MXFP8
and block-FP8 checkpoints at startup. The launches read the norms, the embedding and the LM head in place. The routed
experts are in memory once: the build puts them in one storage with the shared expert's tensors, and SGLang's parameters
point there. The rest are copies, made once at build and listed in the startup log (at widths 4, 8 and 12, 5.7 GiB a
rank for the target and 2.6 GiB for the draft, buffers included):

| module | SGLang | launches |
| --- | --- | --- |
| attention, indexer and dense-MLP projections | bf16 | block FP8 (128 x 128), FP8 activations |
| routed experts | MXFP4, MXFP4 activations | the same weights, MXFP8 activations |
| shared expert | bf16 | the sum of two MXFP4 tensors (1.4 % off the bf16 one, by norm), MXFP8 activations |
| the draft's experts | bf16 | block FP8 |
| router, `W_UK`, `W_UV`, the indexer's `weights_proj` | bf16 | the same values, packed |

So a routed step's arithmetic differs from SGLang's on purpose. `NUMERICS` (GLM-5.3's) has the bounds of check mode.

## The loop

| passes | what a launch reads |
| --- | --- |
| 0 to 25, 26 to 53 (the first cycle), 82 to 105 | GLM-5.3's layer: its own cache, at the top-k of the last indexer launch |
| 54 to 81 (the second cycle) | the first cycle's weights. A row attends to its first-cycle partner's cache at the partner's top-k, and to its newest 128 keys in the pass's own cache, under one softmax |

- Before passes 26, 54 and 82, `edge.py` blends a cycle's output into its input and computes the next blend's factor.
- The first cycle's indexer launches write seven top-k lists of their own, which the second cycle reads again.
- `tables.py` fills a step's rotary factors (GLM-5.4's positions have three axes) and the second cycle's window in one
  launch. It looks the window's slots up in SGLang's request table and the window pool's slot map.

## Widths

A step of S rows runs at the smallest built width of at least S rows. A server builds those its decode graphs need.

| widths | decode, no MTP | MTP (3 steps, 4 draft tokens) | MTP (5 steps, 6 draft tokens) |
| --- | --- | --- | --- |
| 2, 4, 6, 8, 10, 12 | 1 to 12 requests | 1 to 3 requests | 1 to 2 requests |

`spec.TUNED_MOE` gives each width's build options. The docstring of `build_glm5_monokernel` in `glm53/gfx950/kernel.py`
says what they do. GLM-5.3's builds have none of them. They change where and when a launch reads and writes, not its
values, except `share_reads` (4 rows), which also changes the order of a sum.

## Files

| file | contents |
| --- | --- |
| `config.py` | `TEXT_CONFIG`, the config values the kernel builds in |
| `spec.py` | the spec, its refusal reasons, the build and the forward |
| `draft.py` | the spec of the NextN (MTP) draft, on GLM-5.3's |
| `weights.py` | the shared expert and the draft's experts in the launches' formats |
| `tables.py`, `edge.py` | a step's tables and the loop's edges |

Tests: `test/unit/test_glm54_*.py` (CPU), `test/kernels/test_glm54_kernels.py` with the scripts in
`test/kernels/glm53/` (4 GPUs, random weights) and `test/e2e/test_glm54_server.py`, which launches
`test/e2e/glm54_server.py`'s server on the checkpoint `GLM_54_MODEL_PATH` names.

## Serving

```bash
SGLANG_USE_AITER=1 SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST=1 \
python -m sglang.launch_server \
  --model-path OneNexus/GLM-5.4-MXFP4 \
  --tp-size 4 \
  --dsa-prefill-backend triton --dsa-decode-backend triton \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.85 --context-length 131072 \
  --speculative-algorithm EAGLE --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --enable-amd-monokernel
```
