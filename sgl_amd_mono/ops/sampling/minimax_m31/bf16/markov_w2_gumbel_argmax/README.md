# MiniMax M3.1 TP4 Markov sampling

`markov_w2_gumbel_step` adds the Markov correction to one rank's draft logits.
The BF16 inputs include a replicated W1 of shape `[200064, 256]`, a local W2
of shape `[50016, 256]`, and base logits of shape `[B, 50016]`. The local step
returns candidate scores and indices for the cross-rank reduction.

`MarkovTP4Walker` coordinates the four ranks using IPC. Call `supports` before
dispatch and `warmup` before graph capture. The walker handles batches of 1 to
12 requests and writes token IDs to a contiguous int64 tensor of shape
`[B, gamma]`. The PyTorch implementation in `reference.py` provides a reference
for a single step with the corresponding random key and offset.
