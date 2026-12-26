# SPDX-License-Identifier: Apache-2.0
"""The verdict rules of the MiniMax-M3.1 gfx942 checks (``minimax_m31/gfx942_judge.py``),
on CPU: bytes compare a NaN-filled buffer equal to itself and tell -0.0 from 0.0; a
last-place difference fails ``Bytes`` and passes a ``Bound``; a run that compared
nothing, that lacks an announced record, or whose record read other rows than
announced, fails; recorded digests reproduce, and a changed byte, a key never recorded
or another environment does not pass; ``Where`` holds a NaN and an infinity to the same
elements whatever the other values are, and the special values a check puts into a
request's rows stay in those rows and keep their bits."""

import io
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).with_name("minimax_m31")))

import gfx942_cases as C  # noqa: E402
import gfx942_judge as J  # noqa: E402


def _ledger(title="t"):
    return J.Ledger(title, out=io.StringIO())


def _bf16(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g).bfloat16()


def _bump(t, index, steps=1):
    """``t`` with one element moved ``steps`` representable values up."""
    out = t.clone()
    bits = out.view(torch.int16)
    bits[index] += steps
    return out


def test_nan_filled_buffers_are_equal_by_bytes_only():
    a = torch.full((4, 8), float("nan")).bfloat16()
    b = a.clone()
    assert not torch.equal(a, b)  # why a scratch with a NaN fill is compared as bytes
    assert J.same_bytes(a, b)
    ledger = _ledger()
    assert ledger.compare("scratch", a, b, J.Bytes())
    assert ledger.verdict()


def test_a_different_nan_payload_is_a_difference():
    a = torch.full((2, 2), float("nan"), dtype=torch.float32)
    b = a.clone()
    b.view(torch.int32)[0, 0] ^= 1  # still a NaN, another payload
    assert torch.isnan(b).all() and not J.same_bytes(a, b)


def test_negative_zero_is_not_zero_by_bytes():
    a = torch.zeros(3, dtype=torch.bfloat16)
    b = -a
    assert torch.equal(a, b) and not J.same_bytes(a, b)


def test_where_holds_nan_and_inf_to_the_same_elements():
    want = _bf16(4, 8)
    C.poke(want, (1, 2), C.BITS["nan"])
    C.poke(want, (2, 3), C.BITS["inf"])
    C.poke(want, (3, 4), C.BITS["ninf"])
    # other finite values and a NaN of other bits: the same places
    got = _bump(_bf16(4, 8, seed=1), (0, 0))
    C.poke(got, (1, 2), C.BITS["nanp"])
    C.poke(got, (2, 3), C.BITS["inf"])
    C.poke(got, (3, 4), C.BITS["ninf"])
    ok, detail, kind = J.Where().judge(got, want)
    assert ok and kind == "content" and "NaN 1, +Inf 1, -Inf 1" in detail
    assert not J.Bytes().judge(got, want)[0]
    # a NaN smoothed over, one made up, an Inf of the other sign
    for index, bits, text in (
        ((1, 2), 0x3F80, "finite where SGLang's is not: 1"),
        ((0, 5), C.BITS["nan"], "not finite where SGLang's is: 1"),
        ((2, 3), C.BITS["ninf"], "the other sign: 1"),
    ):
        bad = got.clone()
        C.poke(bad, index, bits)
        ok, detail, kind = J.Where().judge(bad, want)
        assert not ok and kind == "content" and text in detail, detail
    assert J.Where().judge(got[:2], want)[2] == "form"


def test_bytes_tell_a_nan_of_other_bits_from_another_value():
    want = _bf16(4, 8)
    C.poke(want, (1, 2), C.BITS["nan"])
    got = want.clone()
    C.poke(got, (1, 2), C.BITS["nanp"])
    ok, detail, _ = J.Bytes().judge(got, want)
    assert (
        not ok and "differing=1" in detail and "nan_for_a_nan_of_other_bits=1" in detail
    )
    ok, detail, _ = J.Bytes().judge(_bump(want, (0, 0)), want)
    assert not ok and "nan_for_a_nan" not in detail
    # declared bitwise on finite values: a NaN for a NaN of any bits, nothing else
    ok, detail, _ = J.Bytes(any_nan=True).judge(got, want)
    assert ok and "1 NaN for a NaN of other bits" in detail
    assert not J.Bytes(any_nan=True).judge(_bump(got, (0, 0)), want)[0]
    inf = want.clone()
    C.poke(inf, (1, 2), C.BITS["inf"])
    assert not J.Bytes(any_nan=True).judge(inf, want)[0]


def test_spoil_rows_touches_one_request_and_keeps_the_bits():
    for rpr in (8, 7):
        base = _bf16(3 * rpr, 2560)
        rows = slice(2 * rpr, 3 * rpr)
        for what in C.SPECIALS:
            t = base.clone()
            C.spoil_rows(t, rows, what, seed=0)
            assert torch.equal(
                t[: rows.start].view(torch.int16), base[: rows.start].view(torch.int16)
            ), what
            mine, bits = t[rows], t[rows].view(torch.int16).to(torch.int32) & 0xFFFF
            if what in C.BITS:
                hit = bits != (base[rows].view(torch.int16).to(torch.int32) & 0xFFFF)
                assert int(hit.sum()) == len(C.PICKS) and bool(
                    (bits[hit] == C.BITS[what]).all()
                )
                assert int(hit.any(1).sum()) == 7  # a row each
            elif what == "big":
                changed = (
                    bits != (base[rows].view(torch.int16).to(torch.int32) & 0xFFFF)
                ).any(1)
                assert int(changed.sum()) == 1 and bool(
                    torch.isfinite(mine.float()).all()
                )
                assert float(mine.float().abs().max()) >= 2.0**125
            elif what == "zero":
                assert bool((bits == 0).all())
            elif what == "negzero":
                assert bool((bits == 0x8000).all())
            else:
                assert (
                    bool(((bits & 0x7F80) == 0).all())
                    and bool(((bits & 0x7F) != 0).all())
                    and bool((bits >> 15).any())
                )
            again = base.clone()
            C.spoil_rows(again, rows, what, seed=0)
            assert torch.equal(again.view(torch.int16), t.view(torch.int16))


def test_shape_and_dtype_are_part_of_bytes():
    a = _bf16(4, 6)
    assert not J.same_bytes(a, a.reshape(6, 4))
    assert not J.same_bytes(a, a.view(torch.int16))
    ledger = _ledger()
    assert not ledger.compare("out", a, a.reshape(6, 4), J.Bytes())
    assert ledger.records[-1]["kind"] == "form"


def test_one_last_place_step_fails_bytes_and_passes_a_bound():
    want = _bf16(8, 256)
    got = _bump(want, (5, 17))
    ledger = _ledger()
    assert not ledger.compare("out", got, want, J.Bytes())
    rec = ledger.records[-1]
    assert rec["kind"] == "content" and "differing=1" in rec["detail"]
    assert "first=(5, 17)" in rec["detail"] and "rows=[5]" in rec["detail"]
    assert "max_bf16_steps=1" in rec["detail"]
    assert ledger.compare("out_bound", got, want, J.Bound(0.99999, 1e-2))
    assert not ledger.verdict()  # the failed bytes record stands


def test_bound_rejects_nan_and_wrong_values():
    want = _bf16(8, 64)
    bad = want.clone()
    bad[0, 0] = float("nan")
    ledger = _ledger()
    assert not ledger.compare("nan", bad, want, J.Bound(0.9, 1.0))
    assert not ledger.compare("neg", -want, want, J.Bound(0.9, 1.0))
    assert not ledger.compare(
        "scaled", (want.float() * 1.1).bfloat16(), want, J.Bound(0.99999, 2e-3)
    )
    assert ledger.compare("same", want.clone(), want, J.Bound(0.99999, 2e-3))


def test_within_takes_the_final_rounding_and_the_given_slack():
    exact = torch.randn(
        4, 32, generator=torch.Generator().manual_seed(1), dtype=torch.float64
    )
    got = exact.bfloat16()  # the exact value rounded once
    zero = torch.zeros_like(exact)
    ok, detail, _ = J.Within(exact, zero).judge(got)
    assert ok, detail
    off = _bump(got, (2, 3), steps=2)  # two representable values away
    ok, detail, _ = J.Within(exact, zero).judge(off)
    assert not ok and "outside=1" in detail
    ok, _, _ = J.Within(exact, torch.full_like(exact, 1.0)).judge(off)
    assert ok
    nan = got.clone()
    nan[0, 0] = float("nan")
    assert not J.Within(exact, zero).judge(nan)[0]


def test_a_run_that_compared_nothing_fails():
    ledger = _ledger()
    assert not ledger.passed() and not ledger.verdict()
    assert "nothing was compared" in ledger.out.getvalue()


def test_an_announced_record_must_be_there_and_have_read_its_rows():
    a = _bf16(8, 16)
    ledger = _ledger()
    ledger.expect("w8:out", rows=8)
    ledger.expect("w16:out", rows=16)
    assert ledger.compare("w8:out", a, a.clone(), J.Bytes())
    assert not ledger.verdict()  # the 16-row record never ran
    assert "CHECK MISSING w16:out: no passing record" in ledger.out.getvalue()

    ledger = _ledger()
    ledger.expect("w16:out", rows=16)
    assert ledger.compare(
        "w16:out", a, a.clone(), J.Bytes()
    )  # 8 rows under the 16-row key
    assert not ledger.verdict()
    assert "read [8] rows, announced 16" in ledger.out.getvalue()

    ledger = _ledger()
    ledger.expect("w8:out", rows=8)
    assert ledger.compare("w8:out", a, a.clone(), J.Bytes())
    assert ledger.verdict()
    assert "rows compared [8]" in ledger.out.getvalue()


def test_an_error_or_a_missing_tensor_is_never_a_pass():
    a = _bf16(8, 16)
    ledger = _ledger()
    ledger.compare("ok", a, a.clone(), J.Bytes())
    ledger.error("candidate", "raised RuntimeError")
    assert not ledger.verdict()
    ledger = _ledger()
    ledger.compare("ok", a, a.clone(), J.Bytes())
    assert not ledger.compare("out", None, a, J.Bytes())
    assert not ledger.verdict()


def test_records_carry_the_shape_and_rows_they_read():
    a = _bf16(24, 6144)
    ledger = _ledger()
    ledger.compare("out", a, a.clone(), J.Bytes())
    rec = ledger.records[0]
    assert (
        rec["rows"] == 24 and rec["shape"] == (24, 6144) and rec["dtype"] == "bfloat16"
    )
    assert (
        "rows=24 shape=(24, 6144) dtype=bfloat16 criterion=bytes"
        in ledger.out.getvalue()
    )


def test_parse_criterion():
    assert isinstance(J.parse_criterion("bytes"), J.Bytes)
    b = J.parse_criterion("bound:0.99999:2e-3")
    assert (b.cos_min, b.rel_max) == (0.99999, 2e-3)
    with pytest.raises(ValueError):
        J.parse_criterion("allclose")


def test_digests_record_then_reproduce(tmp_path):
    path = str(tmp_path / "d.json")
    env = {"flydsl": "0.5.5", "arch": "gfx942"}
    out = _bf16(8, 64)
    table = J.Digests(path, "record", env)
    ledger = _ledger()
    assert table.check(ledger, "ffn|w8|out", out)
    table.save()

    table = J.Digests(path, "verify", env)
    ledger = _ledger()
    assert table.check(ledger, "ffn|w8|out", out.clone())
    assert ledger.verdict()
    # one last-place step, the same values in another shape, and a key never recorded
    assert not table.check(ledger, "ffn|w8|out", _bump(out, (0, 0)))
    assert not table.check(ledger, "ffn|w8|out", out.reshape(4, 128))
    assert not table.check(ledger, "ffn|w16|out", out)
    assert not ledger.verdict()


def test_digests_of_another_environment_do_not_pass(tmp_path):
    path = str(tmp_path / "d.json")
    out = _bf16(8, 64)
    table = J.Digests(path, "record", {"flydsl": "0.5.0"})
    table.check(_ledger(), "k", out)
    table.save()
    ledger = _ledger()
    assert not J.Digests(path, "verify", {"flydsl": "0.5.5"}).check(ledger, "k", out)
    assert "record again" in ledger.out.getvalue()


def test_record_mode_does_not_overwrite_a_recorded_digest(tmp_path):
    path = str(tmp_path / "d.json")
    out = _bf16(8, 64)
    table = J.Digests(path, "record", {})
    table.check(_ledger(), "k", out)
    table.save()
    table = J.Digests(path, "record", {})
    ledger = _ledger()
    assert not table.check(ledger, "k", _bump(out, (1, 1)))
    table.save()
    assert J.Digests(path, "verify", {}).check(_ledger(), "k", out)
