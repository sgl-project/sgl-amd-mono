# SPDX-License-Identifier: Apache-2.0
"""KL of decode against prefill after long prompts, on a running server.

    python scripts/ci/long_context.py --base-url http://127.0.0.1:31000 --model PATH \\
        --prompts 90000:16:4,280000:16:2 --out kl.json

``--prompts``: tokens:how many:sent together, for each length. A prompt is the start of a
LongBench-v2 document. The server decodes NEW_TOKENS tokens after it, twice: "fresh", from
an empty cache, and "cached", one turn later (the prompt, that answer and the document's
next FOLLOW tokens), which reads the prompt's KV and the KV the first decode wrote from the
prefix cache. Then a prefill from an empty cache, SGLang's own path, scores the tokens of
both: a decode step that computes something else gave them other logprobs. (The estimate of
the KL is that of SGLang's kl_test_utils, on greedy tokens.)

Writes {"90000 fresh": a list for each row of the batch, of the mean KL of each prompt sent
in it, "90000 cached": ...}. Anything that was not measured whole is an error.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import requests

NEW_TOKENS, FOLLOW = 512, 256


def documents(model, tokens, count):
    """The first ``count`` LongBench-v2 documents of ``tokens`` tokens and FOLLOW more."""
    from datasets import load_dataset
    from sglang.srt.hf_transformers.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(model, trust_remote_code=True)
    found, seen = [], set()
    for row in load_dataset("THUDM/LongBench-v2", split="train"):
        text = row["context"]
        # several questions share a document; 8 characters a token is ample
        if len(text) < 3 * tokens or text[:2000] in seen:
            continue
        seen.add(text[:2000])
        ids = tokenizer.encode(text[: 8 * tokens], add_special_tokens=False)
        if len(ids) >= tokens + FOLLOW:
            found.append(ids[: tokens + FOLLOW])
        if len(found) == count:
            return found
    raise SystemExit(f"only {len(found)} documents of {tokens} tokens")


def generate(url, input_ids, new_tokens, logprob_start_len):
    r = requests.post(
        f"{url}/generate",
        json={
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": new_tokens,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": logprob_start_len,
        },
        timeout=3600,
    )
    r.raise_for_status()
    return r.json()


def decode(url, batch):
    """[(output ids, their logprobs, tokens read from the prefix cache)] of a batch."""
    out = []
    for r in generate(url, batch, NEW_TOKENS, -1):
        ids, meta = r["output_ids"], r["meta_info"]
        logprobs = meta["output_token_logprobs"]
        # (an aborted request returns 200 with the tokens it had)
        if len(ids) != NEW_TOKENS or [x[1] for x in logprobs] != ids:
            raise SystemExit(f"{len(ids)} tokens decoded: {meta.get('finish_reason')}")
        out.append((ids, [x[0] for x in logprobs], meta["cached_tokens"]))
    return out


def flush(url):
    for _ in range(60):  # refused while a request is still being cleaned up
        if requests.post(f"{url}/flush_cache", timeout=60).ok:
            return
        time.sleep(1)
    raise SystemExit("the cache was not flushed")


def kl(scored, decoded):
    r = np.subtract(scored, decoded)
    mean = float(np.mean(np.exp(r) - 1 - r))
    if not np.isfinite(mean):  # on the off side it would hide any KL of the on side
        raise SystemExit("the KL of an answer is not finite")
    return mean


def measure(url, docs, tokens):
    """Each document's (fresh KL, cached KL, tokens of the second turn read from the cache)."""
    flush(url)
    first = decode(url, [d[:tokens] for d in docs])
    turns = [
        d[:tokens] + ids + d[tokens:] for d, (ids, *_) in zip(docs, first, strict=True)
    ]
    second = decode(url, turns)
    flush(url)
    for turn, (_, lp1, _), (ids, lp2, hit) in zip(turns, first, second, strict=True):
        after = (turn + ids)[tokens:]  # the first answer, FOLLOW tokens, the second
        got = generate(url, turn + ids, 0, tokens - 1)["meta_info"]
        got = got["input_token_logprobs"][-len(after) :]
        if [x[1] for x in got] != after:
            raise SystemExit("the prefill scored other tokens")
        scored = [x[0] for x in got]
        yield kl(scored[:NEW_TOKENS], lp1), kl(scored[-NEW_TOKENS:], lp2), hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-prefix-cache", action="store_true", help="fresh alone")
    args = ap.parse_args()
    out = {}
    for part in args.prompts.split(","):
        tokens, count, together = map(int, part.split(":"))
        docs = documents(args.model, tokens, count)
        rows = []
        for i in range(0, count, together):
            rows += measure(args.base_url, docs[i : i + together], tokens)
            print(
                tokens, *(f"{a:.4f} {b:.4f} ({hit} cached)" for a, b, hit in rows[i:])
            )
        by_row = [rows[r::together] for r in range(together)]
        out[f"{tokens} fresh"] = [[a for a, _, _ in row] for row in by_row]
        if args.no_prefix_cache:  # the second turn was prefilled: the first test again
            continue
        if missed := [i for i, (*_, hit) in enumerate(rows) if hit <= tokens]:
            raise SystemExit(f"not from the prefix cache: turn two of prompts {missed}")
        out[f"{tokens} cached"] = [[b for _, b, _ in row] for row in by_row]
    Path(args.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
