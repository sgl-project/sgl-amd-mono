# SPDX-License-Identifier: Apache-2.0
"""Describe the same physical shapes that the loaded model uses."""

from contextlib import contextmanager
from dataclasses import asdict

from sgl_amd_mono.minimax_m31.ops import gemm_mxfp8 as mxfp8

MODEL = "minimax_m31"
OP = "gemm.mxfp8"


def case_id(key):
    return f"{MODEL}/{key.arch}/{OP}/{key.n}x{key.k}/{key.x}/{key.weight}/{key.mode}"


def parse_case(value):
    try:
        model, arch, op, dims, x, weight, mode = value.split("/")
        n, k = map(int, dims.split("x"))
    except ValueError:
        raise ValueError(f"Malformed case ID: {value}") from None
    if model != MODEL or op != OP or min(n, k) < 1:
        raise ValueError(f"Unknown case: {value}")
    return mxfp8.Key(n=n, k=k, x=x, arch=arch, weight=weight, mode=mode)


def explain(key, logical, padded=None):
    physical = logical if padded is None else padded
    if logical <= 0 or physical < logical:
        raise ValueError("Padding must preserve every input row")
    row = mxfp8.lookup(key, physical)
    reason = None
    if key not in mxfp8.ROUTES:
        reason = "Unsupported local shape, architecture, layout or mode"
    elif row is None:
        reason = "No schedule for the physical row count"
    elif not mxfp8.covers(key.n, key.k):
        reason = "Incomplete coverage for this packed weight"
    return {
        "case_id": case_id(key),
        "m": logical,
        "physical_m": physical,
        "interval": [row.first, row.last] if row else None,
        "config": asdict(row.config) if row else None,
        "reference": "test/kernels/gemm/mxfp8/reference.py",
        "cases": "test/kernels/gemm/mxfp8/cases.py",
        "consumer": "gemm.minimax_m31.mxfp8",
        "fallback": reason,
    }


def candidate_config(key, m, candidate):
    """Use only schedules declared for this geometry and this M."""
    if key.x != "bf16":
        raise ValueError("The full linear driver takes BF16 activations")
    if candidate not in ("served", "row_major"):
        raise ValueError(f"Unknown candidate: {candidate}")
    if reason := explain(key, m)["fallback"]:
        raise ValueError(reason)
    # The second route is a complete BF16 -> row-major quantize -> GEMM
    # alternative. Do not feed shuffled activations into a row-major tile.
    alternative = key if candidate == "served" else key._replace(x=candidate)
    return mxfp8.lookup(alternative, m).config


@contextmanager
def trial_row(key, m, config):
    """Override one physical row in the offline process only."""
    original = mxfp8.ROUTES[key]
    hit = mxfp8.lookup(key, m)
    if hit is None:
        raise ValueError("Cannot tune an unserved row")
    if hit.config == config:
        yield
        return
    split = []
    for row in original:
        if row is not hit:
            split.append(row)
            continue
        if row.first < m:
            split.append(row._replace(last=m - 1))
        split.append(mxfp8.Rows(m, m, config))
        if m < row.last:
            split.append(row._replace(first=m + 1))
    mxfp8.validate(split)
    mxfp8.ROUTES[key] = tuple(split)
    try:
        yield
    finally:
        mxfp8.ROUTES[key] = original
