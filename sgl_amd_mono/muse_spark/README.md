# Muse Spark: DFlash2 on MI355X

The Quark MXFP4 model uses TP8 and EP8 on a single node. One DFlash2 request has eight verify rows. With `--enable-amd-monokernel`, all 16 verify widths through 64 requests (8 to 512 rows) are enabled by default; builds that lack the preshuffled wide layouts fall back to 8 and 16 rows automatically.

## Run

Use a ROCm SGLang image with the Muse Spark model, AITER, FlyDSL and the AMD plugin interface. Install this checkout following the [repository instructions](../../README.md). The [serving test recipe](../../test/e2e/muse_spark_server.py) uses the following settings:

```bash
export SGLANG_USE_AITER=1 SGLANG_USE_AITER_UNIFIED_ATTN=1 SGLANG_USE_AITER_AG=1
export MUSE_MOE_BACKEND=flydsl SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV=0
export HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0
python3 -m sglang.launch_server \
  --model-path amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  --tp-size 8 --ep-size 8 --enable-amd-monokernel \
  --attention-backend aiter --page-size 16 --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.70 --max-running-requests 128 --swa-full-tokens-ratio 0.2 \
  --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 12 16 24 32 40 48 56 64 65 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2 \
  --speculative-draft-attention-backend triton \
  --speculative-num-draft-tokens 8 --speculative-draft-window-size 2048 \
  --reasoning-parser muse --tool-call-parser muse --sampling-defaults model \
  --watchdog-timeout 1800 --chunked-prefill-size 32512 --max-prefill-tokens 32512
```

Check the startup lines for `muse_spark_hip` and `muse_spark_dflash2_draft_hip`. The target covers the listed batches through 64; batch 65 exercises the normal SGLang forward. A graph can pad to the next supported batch, so keep 8 and 16 in the list to serve small requests at their original widths. The wide kernels do not handle plain decode or prefill.

## Execution

- **Target, 8 and 16 rows:** the layer launch uses the existing TP expert slices. The gate/up and down weights and scales are packed in matrix-instruction lane order when building those slices.
- **Target, 24 to 512 rows:** use the original BF16 attention projections, BF16 unpooler and FP8 KV cache. Full-attention layers share a request plan. Selected sliding-window widths merge the existing split results with RMSNorm and the gate. The 32- and 64-row paths overlap expert reduction and column-sharded BF16 unpooling with the next layer's BF16 QKV projection. Uncovered verify batches past 512 rows stay on SGLang's preshuffled `a4w4` experts.
- **Expert parallelism:** at multiples of 64 rows, each rank owns a contiguous shard of the residual stream between the first and last layers. The owner broadcasts the top-8 IDs and scores, and each rank gathers the packed MXFP4 activations and scales. Each rank keeps its original 32 experts. The first and last layers use BF16 experts.
- **Draft:** 8 and 16 rows use the fused layer launch. At 32 and 64 rows the MLP reads the loaded BF16 tiles and overlaps the sublayer all-reduce with the grouped convolution, norm and next coefficient projection. At 192, 256, 320, 384, 448 and 512 rows each rank processes whole eight-token blocks between the TP projections. Other draft graphs run SGLang's forward.

The wide target reads the loader's FP8 pooler, BF16 unpooler, packed router and preshuffled MXFP4 experts (`a4w4_weights`) in place. With TP experts enabled (the default), the plugin replaces each layer's duplicate unshuffled MXFP4 copy with its TPX slice at build time (or unshuffles from `a4w4_weights` if native weights were already dropped), keeping two MXFP4 copies in HBM (`a4w4_weights` + TPX) instead of three (~47.8 GiB/rank saved) and keeping SGLang's `--mem-fraction-static` KV sizing accurate up through `0.88`.

The spec checks both residuals and attention inputs against the original tolerance bounds. [Attention tests](../../test/kernels/test_muse_spark_wide_attention.py) compare BF16 projections, KV writes and split reductions byte for byte, including graph replays with different lengths. [Kernel tests](../../test/kernels/test_muse_spark_wide_verify.py) check route packing, expert tiling, the FFN boundary and the draft MLP against their references; the [TP8 tests](../../test/kernels/test_muse_spark_wide_tp8.py) cover graph replay, peer reductions and a stalled rank. The [serving test](../../test/e2e/test_muse_spark_server.py) checks routing, then scores generated tokens again through prefill.
