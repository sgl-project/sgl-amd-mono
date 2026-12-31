# SPDX-License-Identifier: Apache-2.0
"""scripts/ci: a significant accuracy loss fails only when a second run shows it too."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ci"))
import run_model  # noqa: E402
from report import accuracy_result, losses_to_confirm  # noqa: E402

MODEL = "qwen38_flash_next"
# (lost, gained) against the off run: the nightlies of 2026-12-28 and 2026-12-27
LOSS, NOISE = (7, 1), (4, 4)


def scored(lost=0, gained=0):
    """1319 questions of which the off run has the last 30 wrong: ``lost`` of its right
    ones wrong, ``gained`` of its wrong ones right."""
    right = {str(i): float(lost <= i < 1289 or i >= 1319 - gained) for i in range(1319)}
    return {"score": sum(right.values()) / 1319, "per_question": right}


def result(on, again=None, mode="nightly", name="gsm8k"):
    acc = {"off": {name: scored()}, "on": {name: scored(*on)}}
    if again:
        got = again if isinstance(again, dict) else scored(*again)
        acc["on-again"] = {name: got}
    return {"mode": mode, "extra": name == "gpqa", "accuracy": acc}


def test_only_a_significant_loss_is_measured_again():
    assert losses_to_confirm(MODEL, result(LOSS)) == ["gsm8k"]
    assert losses_to_confirm(MODEL, result(NOISE)) == []
    assert losses_to_confirm(MODEL, result((1, 7))) == []
    # GPQA gates in a PR run alone
    assert losses_to_confirm(MODEL, result(LOSS, mode="pr", name="gpqa")) == ["gpqa"]
    assert losses_to_confirm(MODEL, result(LOSS, mode="weekly", name="gpqa")) == []


def test_a_side_without_a_score_is_not_measured_again():
    for side in ("on", "off"):
        r = result(LOSS)
        r["accuracy"][side] = {"gsm8k": {"error": "server did not start"}}
        assert losses_to_confirm(MODEL, r) == []
        assert accuracy_result(MODEL, r)[0] == "fail"


@pytest.mark.parametrize("mode", ["pr", "nightly", "weekly"])
@pytest.mark.parametrize(
    "again, state, text",
    [
        (LOSS, "fail", "measured again: on 0.9727, 7 lost / 1 gained, p=0.035"),
        (NOISE, "warn", "4 lost / 4 gained, p=0.637 (not confirmed; warning)"),
        ({"error": "exit 1"}, "fail", "measured again: exit 1"),
        (None, "fail", "7 lost / 1 gained, p=0.035 < 0.05: significant loss"),
    ],
)
def test_the_second_run_decides(mode, again, state, text):
    r = result(LOSS, again, mode)
    if mode == "weekly":  # (its other benchmarks only warn, and are not scored here)
        r["accuracy"]["on"].update({n: scored() for n in ("gpqa", "aime26")})
        r["accuracy"]["off"].update({n: scored() for n in ("gpqa", "aime26")})
    got = accuracy_result(MODEL, r)
    assert got[0] == state and text in got[1]


@pytest.mark.parametrize(
    "on, sides",
    [(LOSS, ["on", "off", "on-again"]), (NOISE, ["on", "off"])],
)
def test_the_job_starts_a_second_server_only_for_a_loss(on, sides):
    run = object.__new__(run_model.Run)
    run.args = SimpleNamespace(mode="nightly", pr="pr")
    run.key, run.m = MODEL, run_model.MODELS[MODEL]
    run.result = {"mode": "nightly", "accuracy": {}}
    run.install = lambda src: None
    scores = {"on": on, "off": (0, 0), "on-again": NOISE}
    ran = []

    def side(check, side, mono, evals=(), fresh=False):
        if evals:
            ran.append(side)
            assert mono == (side != "off")
            run.result["accuracy"][side] = {n: scored(*scores[side]) for n in evals}

    run.side = side
    assert run.server_accuracy("")[0] == ("warn" if on == LOSS else "pass")
    assert ran == sides
