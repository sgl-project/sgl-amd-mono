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
from report import accuracy_result, new_failures  # noqa: E402

SAME = (0.9, 0.9)


def scored(score):
    """A benchmark's result: the first ``score`` of 200 questions right, or an error."""
    if score is None:
        return {"error": "exit 1"}
    right = {str(i): float(i < 200 * score) for i in range(200)}
    return {"score": score, "per_question": right}


def result(model, mode, **scores):
    """A run's result; ``scores``: {benchmark: (off, on)}, the others the same."""
    names = evals_for(MODELS[model], mode, extra=True)
    acc = {
        side: {n: scored(scores.get(n, SAME)[i]) for n in names}
        for i, side in enumerate(("off", "on"))
    }
    return {"mode": mode, "extra": True, "accuracy": acc}


def judged(model, mode, **scores):
    return accuracy_result(model, result(model, mode, **scores))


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


@pytest.mark.parametrize(
    "scores, expected",
    [
        ({"gpqa": (0.9, 0.85)}, "warn"),
        # the server stopped: on both sides (2026-12-12), or with the monokernels alone
        ({"gpqa": (None, None)}, "warn"),
        ({"gpqa": (0.9, None)}, "fail"),
        ({"gsm8k": (0.9, 0.85)}, "fail"),
    ],
)
def test_a_loss_of_glm53_on_gpqa_only_warns(scores, expected):
    assert judged("glm53", "weekly", **scores)[0] == expected


def test_each_benchmark_is_a_failure_of_its_own():
    loss, kept, seen = (0.9, 0.85), {}, []
    for mode, scores in (
        ("weekly", {"gsm8k": loss}),
        ("nightly", {"gsm8k": loss, "gpqa": loss}),
        ("nightly", {"gpqa": None}),  # not run: its dataset is gated
        ("nightly", {"gsm8k": loss, "gpqa": loss}),
    ):
        skipped = [n for n, x in scores.items() if x is None]
        r = result("deepseek_v41", mode, **{n: x for n, x in scores.items() if x})
        r["accuracy"]["on"].update({n: {"skipped": "gated"} for n in skipped})
        if mode == "nightly":
            ref = {"from_monokernel_off_ref": True, "measured": "2026-12-26"}
            r["accuracy"]["off"] = {n: x | ref for n, x in r["accuracy"]["off"].items()}
        state, text = accuracy_result("deepseek_v41", r)
        r["checks"] = {"server-accuracy": {"state": state, "detail": text}}
        jobs = [("deepseek_v41", r, "")]
        lines, kept = new_failures(jobs, kept, "12-26", "url", mode)
        rows = [x.split("`") for x in lines if x.startswith("| `")]
        # (an earlier failure's row ends with the night it began)
        seen.append({x[5]: "old" if "[12-26]" in x[-1] else "new" for x in rows})
    assert seen == [
        {"gsm8k": "new"},
        {"gsm8k": "old", "gpqa": "new"},
        {},
        {"gsm8k": "new", "gpqa": "old"},
    ]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Makes the ``Run`` of a weekly server-accuracy, without its servers."""
    monkeypatch.setenv("DEEPSEEK_V41_FLASH_MODEL_PATH", "")  # Run sets it
    monkeypatch.setattr(run_model, "NUM_EXAMPLES", None)  # (a trial run's)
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


def test_a_bad_aime26_fails_the_second_week(run, monkeypatch):
    def week(commit, score):
        """The verdict with ``score`` on, 0.95 off; a commit again is a run again."""
        monkeypatch.setenv("CI_PR_SHA", commit)
        r = run()

        def evals(side, threads, names):
            sides = {n: SAME for n in names} | {"aime26": (0.95, score)}
            r.result["accuracy"][side] = {
                n: scored(x[side == "on"]) for n, x in sides.items()
            }

        r.evals = evals
        return r.server_accuracy(None)

    assert [week(c, 0.90)[0] for c in "aabb"] == ["warn", "warn", "fail", "fail"]
    assert week("c", 0.91)[1].startswith("aime26: off 0.9500 → on 0.9100 (more than")
    assert [week(c, 0.93)[0] for c in "de"] == ["pass", "pass"]
    # no score: the server stopped with the monokernels on
    assert [week(c, None)[0] for c in "ffg"] == ["warn", "warn", "fail"]


@pytest.mark.parametrize(
    "failed, expected",
    [
        # GLM-5.3's monokernel-off GPQA of 2026-12-12: the server stopped halfway
        (149 / 198, {"error": "75.3% of the requests failed"}),
        (1 / 198, {"score": 0.8}),
    ],
)
def test_a_run_with_failed_requests_has_no_score(run, failed, expected):
    r = run()

    def sgl_eval(cmd, name, **_):
        (r.logs / f"{name}.log").write_text("")
        (r.logs / name / "run").mkdir(parents=True)
        agg = {"score": 0.8, "error_rate": failed}
        d = {"total_completion_tokens": 9, "aggregate": agg}
        (r.logs / name / "run/metrics.json").write_text(json.dumps(d))
        return 0

    r.sh = sgl_eval
    r.evals("off", 16, ["gpqa"])
    assert expected.items() <= r.result["accuracy"]["off"]["gpqa"].items()
