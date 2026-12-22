"""The wide builds the prebuild plans (kimi_k31.wide.plan_jobs) on CPU: every launch
the warmup and a served step make has a job, and jobs are named by their builder
arguments, so a prediction and the exact plan meet on the same names."""

from types import SimpleNamespace

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.common import prebuild as pb  # noqa: E402
from sgl_amd_mono.kimi_k31 import wide  # noqa: E402


def _layers():
    """Kimi-K3.1's pattern: a DSA layer every fourth, block writes every twelfth."""
    kda, dsa = {}, {}
    for i in range(1, 93):
        nvb, write = -(-i // 12), i % 12 == 0
        rows = (10, 20, 0)
        if i % 4 == 3:
            dsa[i] = SimpleNamespace(i=i, nvb=nvb, eps=1e-6, o_fmt=0, front_rows=rows)
        else:
            kda[i] = SimpleNamespace(
                i=i,
                t1=i > 1,
                write=write,
                nvb=nvb,
                ip_fmt=0,
                ip_split=False,
                o_fmt=0,
                front_rows=rows,
                up_norm=True,
                eps=1e-6,
                onorm_eps=1e-6,
            )
    entry = {i for i in dsa if i + 1 in kda}
    return kda, dsa, entry


def _plan(captures=frozenset(), buckets=(12, 60)):
    kda, dsa, entry = _layers()
    return wide.plan_jobs(
        L=6,
        buckets=buckets,
        kda=kda,
        dsa=dsa,
        entry=entry,
        start=0,
        end=93,
        captures=set(captures),
        capture_stream="attn_res",
        state_bf16=False,
        ring=True,
    )


def test_every_launch_of_a_step_has_a_job():
    kda, dsa, entry = _layers()
    steps = wide._step_variants(
        start=0, end=93, kda=kda, dsa=dsa, entry=entry, captures=set(),
        capture_stream="attn_res",
    )  # fmt: skip
    assert [i for _, i, _, _ in steps] == sorted(set(kda) | set(dsa))
    jobs = _plan(buckets=(12,))
    step_jobs = [j for j in jobs if j[1].endswith("_step")]
    assert len(step_jobs) == len(steps)


def test_jobs_are_named_by_their_arguments():
    a, b = _plan(), _plan()
    names = [pb.job_name(j[3], j[4]) for j in a]
    assert names == [pb.job_name(j[3], j[4]) for j in b]
    # each bucket's builds are its own
    by_bucket = {}
    for j, n in zip(a, names):
        by_bucket.setdefault(j[0], set()).add(n)
    assert not by_bucket[12] & by_bucket[60]


def test_a_capture_adds_the_variant_of_the_next_layer():
    plain = {pb.job_name(j[3], j[4]) for j in _plan()}
    captured = _plan(captures={75})
    extra = [j for j in captured if pb.job_name(j[3], j[4]) not in plain]
    assert extra and {j[2] for j in extra} == {76}
    assert all(j[4]["capture"] == "attn_res" for j in extra)
