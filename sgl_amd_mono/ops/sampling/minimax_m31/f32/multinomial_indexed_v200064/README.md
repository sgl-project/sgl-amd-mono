# MiniMax M3.1 indexed multinomial sampling

`multinomial_indexed(probs, row_idx, seed, out=None)` draws one token per
request directly from `probs[b, row_idx[b], :]`. Pass contiguous FP32
probabilities shaped `[B, stride, 200064]` and a contiguous int32 or int64
index vector of length `B`. Each index must be in `[0, stride)`, and the
selected distribution must have positive total mass.

The FlyDSL kernel uses an exponential race over the selected vocabulary row.
It writes a contiguous int64 vector of length `B`. Supply `out` to reuse an
existing buffer, and call `warmup_multinomial_indexed` before graph capture.
