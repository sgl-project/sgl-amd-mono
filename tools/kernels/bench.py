# SPDX-License-Identifier: Apache-2.0
"""Compare both full linear calls under normal dispatch with identical tensors."""

from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from runpy import run_path
from statistics import median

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


def _capture(call, stream, mode, verify=None):
    import torch

    if mode == "eager":
        if verify:
            verify()
        return call
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        if verify:
            verify()
        out = call()

    def replay():
        graph.replay()
        return out

    return replay


def _time(call, repeats):
    import torch

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / repeats


def run(key, m, candidate, *, rounds=None, replays=None):
    """Exercise both routes in an isolated process using the production selector."""
    config = candidate_config(key, m, candidate)
    selected = candidate_config(key, m, "served")
    if rounds is not None and (rounds < 2 or not replays or replays < 1):
        raise ValueError("Specify at least two rounds and one replay")

    import torch

    from sgl_amd_mono.minimax_m31.ops.gemm.common import gemm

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

        def verify(expected_config=selected):
            if gemm._select_config(m, key.n, key.k) != expected_config:
                raise RuntimeError("Normal dispatch did not select the requested row")

        def served():
            return gemm.mxfp8_linear(x, weight, scales)

        def trial():
            return trial_row(key, m, config)

        # Warm the exact two configurations even if eager has a different row.
        # No selector assertion or reference work enters a timed call.
        for cfg in (selected, config):
            y = gemm.mxfp8_linear(x, weight, scales, config=cfg)
            torch.testing.assert_close(y, expected, atol=0, rtol=0)
        a = _capture(served, stream, key.mode, verify)
        with trial():
            b = _capture(served, stream, key.mode, lambda: verify(config))
        control = _capture(served, stream, key.mode, verify)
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
                first = _time(a, replays)
                with trial() if candidate else nullcontext():
                    middle = [_time(other, replays) for _ in range(2)]
                return [first, *middle, _time(a, replays)]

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
