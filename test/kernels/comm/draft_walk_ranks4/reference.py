# SPDX-License-Identifier: Apache-2.0
"""SGLang's own draft step, run on the whole vocabulary of one GPU."""


def walk(w1, w2, base, anchor, temperatures, key, offset):
    import torch
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep

    tokens, logits, prev = [], torch.empty_like(base), anchor
    for step in range(base.shape[1]):
        prev = MarkovSampleStep.execute(
            base_logits=base[:, step],
            bias=(w1[prev].float() @ w2.float().T).bfloat16(),
            temperatures=temperatures,
            key=key,
            offset=offset,
            step=step,
            step_dtype=torch.bfloat16,
            logits_out=logits[:, step],
        )
        tokens.append(prev)
    return torch.stack(tokens, dim=1), logits
