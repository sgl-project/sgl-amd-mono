# SPDX-License-Identifier: Apache-2.0
"""scripts/ci: the benchmarks a run has, and the verdict of server-accuracy."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import run_model  # noqa: E402
from models import MODELS, evals_for  # noqa: E402
from report import accuracy_result  # noqa: E402

SAME = (0.9, 0.9)


def scored(score):
    """A benchmark's result: the first ``score`` of 200 questions right, or an error."""
    if score is None:
        return {"error": "exit 1"}
    right = {str(i): float(i < 200 * score) for i in range(200)}
    return {"score": score, "per_question": right}


def judged(model, mode, **scores):
    """The verdict of a run; ``scores``: {benchmark: (off, on)}, the others the same."""
    names = evals_for(MODELS[model], mode, extra=True)
    acc = {
        side: {n: scored(scores.get(n, SAME)[i]) for n in names}
        for i, side in enumerate(("off", "on"))
    }
    return accuracy_result(model, {"mode": mode, "extra": True, "accuracy": acc})


@pytest.mark.parametrize(
    "model, run, extra, gpqa",
    [
        ("deepseek_v41", "pr", False, True),
        ("deepseek_v41", "nightly", False, True),
        ("qwen38_flash_next", "nightly", False, True),
        ("glm53", "pr", False, False),
        ("glm53", "pr", True, True),
        ("glm53", "nightly", True, False),
        ("kimi_k31", "pr", False, False),
        ("kimi_k31", "weekly", False, True),
    ],
)
def test_who_runs_gpqa(model, run, extra, gpqa):
    assert ("gpqa" in evals_for(MODELS[model], run, extra)) == gpqa


@pytest.mark.parametrize("mode", ["pr", "nightly", "weekly"])
def test_gpqa_gates_in_every_run(mode):
    assert judged("deepseek_v41", mode, gpqa=(0.9, 0.88))[0] == "pass"  # 4 lost
    state, text = judged("deepseek_v41", mode, gpqa=(0.9, 0.85))  # 10 lost
    # the reports quote the start of the text: what failed comes first
    assert state == "fail" and text.startswith("gpqa: ")


def test_glm53_gpqa_only_warns():
    for on in (0.85, None):
        assert judged("glm53", "weekly", gpqa=(0.9, on))[0] == "warn"
    assert judged("glm53", "weekly", gsm8k=(0.9, 0.85))[0] == "fail"


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Makes the ``Run`` of a weekly server-accuracy, without its servers."""
    monkeypatch.setenv("DEEPSEEK_V41_FLASH_MODEL_PATH", "")  # Run sets it
    (tmp_path / "monokernel_off_ref").mkdir()
    args = SimpleNamespace(
        model="deepseek_v41", mode="weekly", checks="server-accuracy", pr=ROOT
    )
    args.out, args.cache = tmp_path / "out", tmp_path

    def make():
        r = run_model.Run(args)
        r.install = r.stop = r.routing = lambda *_: None
        r.serve = lambda *_: ("server", "model", [])
        return r

    return make


def test_a_low_aime26_fails_the_second_week(run):
    def week(off, on):
        r = run()

        def evals(side, threads, names):
            sides = {n: SAME for n in names} | {"aime26": (off, on)}
            r.result["accuracy"][side] = {
                n: scored(x[side == "on"]) for n, x in sides.items()
            }

        r.evals = evals
        return r.server_accuracy(None)

    assert week(0.95, 0.90)[0] == "warn"
    state, text = week(0.95, 0.91)
    assert state == "fail" and text.startswith("aime26: off 0.9500 → on 0.9100")
    assert week(0.95, 0.93)[0] == "pass"
    assert week(0.95, 0.90)[0] == "warn"
    assert week(0.95, None)[0] == "warn"  # no score: the week before still counts
    assert week(0.95, 0.90)[0] == "fail"


def test_a_run_with_failed_requests_has_no_score(run):
    r = run()

    def sgl_eval(cmd, name, **_):
        """GLM-5.3's monokernel-off GPQA of 2026-12-12: the server stopped halfway."""
        (r.logs / f"{name}.log").write_text("")
        (r.logs / name / "run").mkdir(parents=True)
        d = {"total_completion_tokens": 9, "aggregate": {"score": 0.23}}
        d["aggregate"]["error_rate"] = 149 / 198
        (r.logs / name / "run/metrics.json").write_text(json.dumps(d))
        return 0

    r.sh = sgl_eval
    r.evals("off", 16, ["gpqa"])
    assert r.result["accuracy"]["off"]["gpqa"] == {
        "error": "75.3% of the requests failed"
    }
