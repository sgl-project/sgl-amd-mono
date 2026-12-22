# MiniMax M3.1 MXFP8 vocabulary projection

Each TP4 rank computes logits for 50,016 vocabulary entries from 6,144 hidden
features. Pack the contiguous BF16 weight shard of shape `[50016, 6144]` once
with `pack_mxfp8_weight`. Reserve scratch space with `preallocate_workspace`
and warm the required launch variants before graph capture.

`mxfp8_gemm_n50016_k6144` quantizes activation rows to MXFP8. A normal call
returns BF16 logits of shape `[M, 50016]` and splits inputs larger than 2,048
rows into chunks. For an indexed call, pass both `row_indices` and `publish`.
The kernel writes the selected rows into the communication pool and returns
`None`. Use `reference_mxfp8_gemm_n50016_k6144` to check the projection.
