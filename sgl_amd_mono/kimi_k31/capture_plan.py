# SPDX-License-Identifier: Apache-2.0
"""Choose additional Kimi-K3.1 verify graph sizes from a TP0 decode log.

Run offline on a log clipped to the workload of interest, for example

    python -m sgl_amd_mono.kimi_k31.capture_plan profile.log --draft-tokens 6 \
        --current 1 2 4 8 12 16 20 24 28 32 36 40 44 48 --extra 8

The cost counts padded target-verify rows in sampled batches. It does not
model kernel time, memory use, or the time required to capture more graphs.
Keep the existing sizes and add only exact launch buckets. Validate actual
captures, memory headroom, accuracy and timing on the target before use.
"""

import argparse
import bisect
import json
import re
from collections import Counter
from pathlib import Path

from sgl_amd_mono.kimi_k31 import wide


def decode_histogram(lines):
    sizes = Counter()
    for line in lines:
        if " TP0 " not in line or "Decode batch," not in line:
            continue
        if "cuda graph: True" not in line:
            continue
        match = re.search(r"#running-req: (\d+)", line)
        if match:
            sizes[int(match[1])] += 1
    return sizes


def padding_rows(histogram, sizes, draft_tokens):
    """Count graph padding before any padding internal to the launch."""
    return draft_tokens * sum(
        count * (sizes[bisect.bisect_left(sizes, n)] - n)
        for n, count in histogram.items()
    )


def plan(histogram, current, draft_tokens, extra):
    """Minimize sampled padding at fixed cap, preferring fewer new graphs on ties."""
    fixed = sorted(set(current))
    if extra < 0 or draft_tokens not in wide.SUPPORTED_L:
        raise ValueError(
            "Expected nonnegative extra graph count and supported draft length"
        )
    if not fixed or fixed[0] < 1 or not histogram:
        raise ValueError("Expected positive graph sizes and nonempty decode samples")
    if any(n < 1 or n > fixed[-1] or c <= 0 for n, c in histogram.items()):
        raise ValueError("Invalid sample count or batch outside the current graph cap")

    exact = set(range(1, wide.NARROW // draft_tokens + 1))
    exact.update(b // draft_tokens for b in wide.buckets(draft_tokens))
    if not set(fixed).issubset(exact):
        raise ValueError(
            "Current capture sizes must use exact Kimi-K3.1 launch buckets"
        )

    # A path to size b with k additions represents every observed batch
    # through b. An edge from a to b pads samples in (a, b] to b. A path
    # may never jump over a required size, even one absent from the log.
    sizes = sorted(set(fixed) | {n for n in exact if n < fixed[-1]})
    states = {0: {0: (0, ())}}
    for b in sizes:
        required = b in fixed
        next_costs = {}
        for a, costs in states.items():
            delta = sum(c * (b - n) for n, c in histogram.items() if a < n <= b)
            for k, (cost, path) in costs.items():
                additions = k + int(not required)
                if additions > extra:
                    continue
                candidate = (cost + delta, path + (b,))
                if additions not in next_costs or candidate < next_costs[additions]:
                    next_costs[additions] = candidate
        if required:
            states.clear()
        if next_costs:
            states[b] = next_costs

    _, _, best = min((cost, k, path) for k, (cost, path) in states[fixed[-1]].items())
    return list(best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--draft-tokens", type=int, required=True)
    parser.add_argument("--current", nargs="+", type=int, required=True)
    parser.add_argument("--extra", type=int, required=True)
    args = parser.parse_args()
    with args.log.open(errors="replace") as f:
        samples = decode_histogram(f)
    current = sorted(set(args.current))
    proposed = plan(samples, current, args.draft_tokens, args.extra)
    print(
        json.dumps(
            dict(
                samples=sum(samples.values()),
                active_rows=args.draft_tokens * sum(n * c for n, c in samples.items()),
                padding_rows_before=padding_rows(samples, current, args.draft_tokens),
                padding_rows_after=padding_rows(samples, proposed, args.draft_tokens),
                cuda_graph_bs_decode=proposed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
