# MiniMax MXFP8 dispatch checks

From the checkout root, use the same Python environment as the ROCm server.
Trials run in a dedicated process. They leave the files and live engines untouched.

```sh
python -m tools.kernels list minimax_m31 --op gemm.mxfp8
id=minimax_m31/gfx950/gemm.mxfp8/6144x8192/bf16/mfma_packed/graph
python -m tools.kernels explain "$id" --m 412 --padded-m 417
python -m tools.kernels check "$id" --m 416:417
python -m tools.kernels bench "$id" --m 4 --candidate row_major --against served
python -m tools.kernels tune "$id" --m 4:8
python -m tools.kernels tune "$id" --m 416:417 --weights rotating --replays 8
```

The ID includes local N × K, activation producer, packed weight layout and
execution mode. Use the physical M on each rank for a GPU check. Ranges include
both endpoints. A table gap prevents converting a weight to a layout the
fallback cannot consume. List and explain work on CPU for all four producers.

Check, bench and tune require gfx950 and BF16 inputs. They use the test suite's
fixed, exactly representable inputs and independent PyTorch result. The
`served` candidate repeats the selected row. `row_major` also starts from BF16
but uses the alternate schedule for row-major activation codes. The conversion
and any reduction are timed along with the projection. Packing a checkpoint
weight is a load-time operation and stays outside the timer. Checks repeat with
negated input after graph capture. Unsupported cases fail before timing.

The runner traces the actual selector calls during one untimed eager call or
graph capture. It rejects a missing route, an unexpected physical shape or a
second lookup that changes the selected schedule. The JSON fields
`baseline_path` and `candidate_path` list the activation producers in call
order. The hook is removed before timing. For a trial the runner
temporarily replaces just the requested physical row in the offline table.
Both sides then run the serving selector, including during graph capture.
The context manager restores the original table even after a failed check.

Each JSON line records the selected range, both configurations, GPU and raw
microseconds per call. A/A compares two independent instances of the baseline.
Each round then measures A/B/B/A against the forced candidate. Negative change
means less GPU time. Compare against the noise and check `same_config` before
interpreting a difference. Eager and graph measurements are separate. Use
`--weights warm` (the default) for one fixed packed weight. With
`--weights rotating`, each replay traverses independent copies of the
packed weight and scales. At least 512 MiB of other weights separate
successive reads of the same address on gfx950. This approximates a cold
weight stream. It does not guarantee a cache miss. The JSON includes
`weight_bytes` and `calls_per_replay`. Times are per projection. Keep the
two modes separate and use the same replay count within a comparison.

Tune compares the registered row-major schedule
by default. It recommends a serving check only when the configurations differ,
both outputs match the reference, and every paired round saves more time
than the largest baseline fluctuation. Results never change a source file.

For a change to the table, check the neighbors on each side of the edited
interval. Run fresh SGLang servers with normal dispatch for both revisions
when the weight layout or prefill graph changes. Verify each rank's physical M
and chosen operator separately from the timing runs. Use matched requests,
hardware, acceptance settings and warmup. Compare prompt latency for prefill
and time per output token for decode. Keep the original choice on a tie or
if correctness or speculative acceptance regresses.
