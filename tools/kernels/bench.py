# SPDX-License-Identifier: Apache-2.0
"""Compare both full linear calls under normal dispatch with identical tensors."""

from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from runpy import run_path
from statistics import median
from unittest.mock import patch

from .routes import candidate_config, explain, trial_row

# The Python stdlib may own the 'test' namespace. Load these exact files from
# this checkout, not an installed test package or a second set of fixtures.
_CASES = Path(__file__).resolve().parents[2] / "test/kernels/gemm/mxfp8"


def summarize(samples):
    """Pair repeated baselines and ABBA timings in each round."""

    def ratio(values):
        a, b, c, d = values
        return 100 * ((b + c) / (a + d) - 1)

    aa = [abs(ratio(r["aa"])) for r in samples]
    ab = [ratio(r["ab"]) for r in samples]
    return {
        "aa_max_abs_pct": max(aa),
        "change_pct": median(ab),
        "worst_change_pct": max(ab),
        "faster_rounds": sum(v < 0 for v in ab),
        "rounds_us": samples,
    }


@contextmanager
def _trace_dispatch(gemm, key, m, expected):
    """Observe the full linear, including the lookup after quantization."""
    route = gemm._route
    producers = []

    def traced(rows, n, k, x):
        if (rows, n, k) != (m, key.n, key.k):
            raise RuntimeError(f"Unexpected physical shape {(rows, n, k)}")
        config = route(rows, n, k, x)
        if config != expected:
            raise RuntimeError(f"Unexpected {x} schedule at M={rows}")
        producers.append(x)
        return config

    # Only the single-process offline check uses this hook. Remove it before
    # taking any timings, including the eager baseline.
    with patch.object(gemm, "_route", traced):
        yield producers
    if not producers or producers[0] != key.x:
        raise RuntimeError("Linear bypassed the requested input route")


def _capture(call, stream, mode):
    import torch

    if mode == "eager":
        call()
        return call
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = call()

    def replay():
        graph.replay()
        return out

    return replay


def _weight_count(weights, pair_bytes):
    if weights == "warm":
        return 1
    if weights != "rotating":
        raise ValueError(f"Unknown weight mode: {weights}")
    # Keep at least 512 MiB of other weights between reads on gfx950.
    return 1 + ((512 << 20) + pair_bytes - 1) // pair_bytes


def _time(call, repeats, calls_per_replay):
    import torch

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / (repeats * calls_per_replay)


def run(key, m, candidate, *, rounds=None, replays=None, weights="warm"):
    """Exercise both routes in an isolated process using the production selector."""
    config = candidate_config(key, m, candidate)
    selected = candidate_config(key, m, "served")
    if rounds is not None and (rounds < 2 or not replays or replays < 1):
        raise ValueError("Specify at least two rounds and one replay")

    import torch

    from sgl_amd_mono.minimax_m31.ops import gemm

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != key.arch:
        raise ValueError("The allocated device does not match this case")
    inputs = run_path(str(_CASES / "cases.py"))["inputs"]
    linear = run_path(str(_CASES / "reference.py"))["linear"]
    report = explain(key, m)
    report.update(
        device=props.name,
        candidate=candidate,
        candidate_config=asdict(config),
        same_config=config == selected,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        x, w, s = inputs((m, key.n, key.k), device="cuda")
        expected = linear(x, w, s)
        weight, scales = gemm.preshuffle_mxfp8_weight(w, s)

        pair_bytes = weight.nbytes + scales.nbytes
        count = _weight_count(weights, pair_bytes)
        ring = [(weight, scales)]
        ring.extend((weight.clone(), scales.clone()) for _ in range(count - 1))
        report.update(
            weights=weights, calls_per_replay=count, weight_bytes=count * pair_bytes
        )

        def served():
            # Capture a full rotation so graph replay never reuses a single address.
            for w_packed, s_packed in ring:
                output = gemm.mxfp8_linear(x, w_packed, s_packed)
            return output

        def trial():
            return trial_row(key, m, config)

        # Warm the exact two configurations even if eager has a different row.
        # No selector assertion or reference work enters a timed call.
        for cfg in (selected, config):
            y = gemm.mxfp8_linear(x, weight, scales, config=cfg)
            torch.testing.assert_close(y, expected, atol=0, rtol=0)
        with _trace_dispatch(gemm, key, m, selected) as baseline_path:
            a = _capture(served, stream, key.mode)
        with trial(), _trace_dispatch(gemm, key, m, config) as candidate_path:
            b = _capture(served, stream, key.mode)
        with _trace_dispatch(gemm, key, m, selected):
            control = _capture(served, stream, key.mode)

        def one_path(path):
            width, extra = divmod(len(path), count)
            if extra or path != path[:width] * count:
                raise RuntimeError("Weight rotation changed the selected route")
            return path[:width]

        report.update(
            baseline_path=one_path(baseline_path),
            candidate_path=one_path(candidate_path),
        )
        for sign in (1, -1):
            if sign < 0:
                x.neg_()
            for call in (a, control):
                torch.testing.assert_close(call(), sign * expected, atol=0, rtol=0)
            with trial():
                torch.testing.assert_close(b(), sign * expected, atol=0, rtol=0)
        report["exact"] = True
        if rounds is not None:
            x.neg_()

            # Both sides pay for the real selector in eager mode. Change
            # the table outside the timer. Graphs retain the captured route.
            def compare(other, *, candidate=False):
                first = _time(a, replays, count)
                with trial() if candidate else nullcontext():
                    middle = [_time(other, replays, count) for _ in range(2)]
                return [first, *middle, _time(a, replays, count)]

            compare(control)
            compare(b, candidate=True)
            samples = []
            for _ in range(rounds):
                samples.append(
                    {
                        "aa": compare(control),
                        "ab": compare(b, candidate=True),
                    }
                )
            report.update(summarize(samples), replays=replays)
        stream.synchronize()
    return report


def recommendation(report):
    """A repeatable kernel win merits a serving check, never an automatic edit."""
    if (
        report["exact"]
        and not report["same_config"]
        and report["worst_change_pct"] < -report["aa_max_abs_pct"]
    ):
        return "check_serving"
    return "keep"
