# Adding a MiniMax operator

Start at [`concat_linear.py`](../sgl_amd_mono/minimax_m31/ops/concat_linear.py).
It projects five hidden states into one local draft shard. You can test the
projection with a single GPU, generated inputs and PyTorch. The model and
checkpoint are only needed for the serving comparison.

## From a request to a kernel

1. SGLang resolves `--model-forward-backend mono` to a registered
   [model spec](../sgl_amd_mono/minimax_m31/forward.py). The
   [binding](../sgl_amd_mono/binding.py) stages the target, draft and
   prefill body through the shared provider lifecycle.
2. When the model loads, [the draft](../sgl_amd_mono/minimax_m31/serving/draft.py)
   calls `concat_linear.prepare(weight)`. It packs the local weight once.
   Each rank keeps a separate handle. Warmup covers every supported tile.
3. For each batch the handle checks shapes, strides and output aliasing.
   It selects a tile by the physical number of rows. A tile can change
   without changing the model, the provider binding or SGLang.
4. In eager mode, [`concat_gather`](../sgl_amd_mono/minimax_m31/ops/comm/concat_gather.py)
   can reduce the FP32 partials and gather four BF16 shards. Its host
   rotates peer buffers. During capture the draft uses the local projection
   and its graph-safe gather instead. SGLang owns capture and replay.

## A standalone projection

The weight has one 6,144-column block per tap. This small integer example
keeps every intermediate sum exact in FP32. Run it in an allocated gfx950 job.

```python
import torch
from sgl_amd_mono.minimax_m31.ops import concat_linear

def inputs(rows, cols):
    return torch.randint(-3, 4, (rows, cols), device="cuda").bfloat16()

weight = inputs(1536, 5 * 6144)
taps = [inputs(57, 6144) for _ in range(5)]
op = concat_linear.prepare(weight)
if isinstance(op, str):
    raise ValueError(op)
op.warm_up()
if reason := op.blocker(taps):
    raise ValueError(reason)
actual = op(taps)
expected = (torch.cat(taps, -1).double() @ weight.double().T).bfloat16()
torch.testing.assert_close(actual, expected, rtol=0, atol=0)
```

`op.reload(new_weight)` updates the packed storage in place. A captured
graph must see the new weight at the same address. The
[single-GPU test](../test/kernels/test_minimax_m31_concat_linear.py)
checks both sides of every schedule boundary, padded strides, chunking
and graph replay. The [four-rank test](../test/kernels/gemm/concat_bf16/cases.py)
checks column order, buffer reuse and warmup coverage.

## What changes with a new kernel?

| Change | Edit in Mono |
| --- | --- |
| Faster implementation for an existing shape | Change the private builder or schedule and test its consumers. Preserve accumulation order and cache keys. |
| New operator in this model | Add `ops/<name>.py` with `prepare`. Put peer work in `ops/comm/<name>.py`. Call it from the model's serving code and add an independent test. |
| Another model with the same lifecycle | Register its architecture and spec in Mono. Implement its forward, loaders and any layout it needs using the existing provider contract. |

A local operator sees tensor dimensions, dtypes, layouts and the device.
Only the communication layer needs ranks, groups and peer lifetimes.
Keep private helpers under the model. Registering every tile in SGLang
would make serving code responsible for each model's dispatch choices.

## When a shape cannot run

A factory can return a reason before changing storage. An optional fusion
can decline while the ordinary backend still understands the tensors.
For example the draft can fall back to the base projection on unsupported
tap metadata. After packing, fail startup if a required handle is missing.
Never retry a partial write or a collective. AITER can only consume layouts
it supports. All ranks must make the same decision before peer work starts.

SGLang allocates KV memory using the provider's layout and factory.
It also owns scheduling, random draws, acceptance rules, graph lifetimes
and result publication. A new capability that changes any of those
responsibilities needs a shared interface review.

Follow the [add-kernel checklist](../.agents/skills/add-kernel/SKILL.md)
for the tests and measurement protocol.
