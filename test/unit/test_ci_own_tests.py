# SPDX-License-Identifier: Apache-2.0
"""A PR test also runs what the PR's own models.py adds: its new tests in their models'
jobs, its new models as jobs of their own (scripts/ci/scope.py, run_model.py, report.py)."""

import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

CI = Path(__file__).resolve().parents[2] / "scripts/ci"
sys.path.insert(0, str(CI))
import report  # noqa: E402
import run_model  # noqa: E402
import scope  # noqa: E402

LIST = "scripts/ci/models.py"
OURS = scope.MODELS["glm53"]["kernel_tests"][0]
NEW, SERVER = "test/kernels/test_new.py", "test/e2e/test_new_server.py"


def entry(name, *tests, more=""):
    listed = ", ".join(f'"{t}"' for t in tests)
    return f"""    "{name}": {{  # a model
        "packages": ["{name}"],
        "kernel_tests": [{listed}],
{more}    }},
"""


@pytest.fixture
def plan(tmp_path):
    """plan(entries, files, ...): what scope.py says of a PR that adds these entries to
    models.py (``old``: it has them, but does not add them; ``patch``: None if GitHub gives
    none) and changes these other files ({name: status, or the name it had}). It gives
    ({model: the tests its job gets}, rules, scope.json's models)."""

    def run(entries, files=(), old=(), patch="", head="", models=""):
        pr, out = tmp_path / "pr", tmp_path / "out"
        new = "".join(entries)
        (pr / "scripts/ci").mkdir(parents=True)
        (pr / LIST).write_text(f"{head}MODELS = {{\n{''.join(old)}{new}}}\n")
        listed = [{"filename": LIST, "status": "modified"}]
        if patch is not None:
            lines = ["@@", *(f" {x}" for x in "".join(old).splitlines())]
            lines += [f"+{x}" for x in (head + new).splitlines()]
            listed[0]["patch"] = "\n".join(lines)
        for name, s in dict(files).items():
            (pr / name).parent.mkdir(parents=True, exist_ok=True)
            if s != "removed":
                (pr / name).touch()
            was = {"status": "renamed", "previous_filename": s}
            listed.append({"filename": name} | (was if "/" in s else {"status": s}))
        (tmp_path / "files.json").write_text(json.dumps(listed))
        cmd = [sys.executable, CI / "scope.py", "--files", "files.json", "--title", "x"]
        cmd += ["--pr-dir", pr, "--out", "scope.json", "--models", models]
        env = {**os.environ, "GITHUB_OUTPUT": str(out)}
        subprocess.run(cmd, cwd=tmp_path, env=env, check=True, capture_output=True)
        got = json.loads((tmp_path / "scope.json").read_text())
        out = dict(x.split("=", 1) for x in out.read_text().splitlines())
        jobs, tests = (json.loads(out[k]) for k in ("matrix", "tests"))
        jobs = {j["model"]: tests.get(j["model"], "") for j in jobs}
        return jobs, got["rules"], got["models"]

    return run


OFF = '        "pr": False,\n'


def test_a_new_model_is_a_job_and_nothing_of_the_pr_runs_in_the_plan(plan, tmp_path):
    # one entry that is no plain literal does not cost the others
    odd = '    "odd": {"packages": [*PKGS], "kernel_tests": TESTS},\n'
    head = f"open('{tmp_path}/ran', 'w')\n"
    jobs, rules, models = plan([entry("one", NEW), odd], {NEW: "added"}, head=head)
    assert jobs == {"one": "", "odd": ""}  # (its job has its tests from its entry)
    assert "server-accuracy" in models["one"]["checks"]
    assert rules["tests"] == ["pass", "1 added, all in this run"]
    assert not (tmp_path / "ran").exists()


def test_new_models_without_a_job_are_named(plan):
    names = ["one", "two", "three"]
    odd = [entry("off", more=OFF), entry("a-b"), entry("common", NEW)]
    jobs, rules, _ = plan([*odd, *map(entry, names)], {NEW: "added"})
    assert set(jobs) == {"one", "two"}
    state, why = rules["new_model"]
    plain = "(not a plain word)"
    assert state == "warn" and f"run: off, {plain}, {plain}, three." in why
    assert rules["tests"][0] == "warn"  # (nor do the tests of `common` run)


def test_a_dispatch_names_any_of_them(plan):
    names = ["one", "two", "off"]
    entries = [entry("one"), entry("two"), entry("off", more=OFF)]
    jobs, rules, _ = plan(entries, models=",".join(names))
    assert set(jobs) == {*names} and rules["new_model"][0] == "pass"


@pytest.mark.parametrize("name", ["a$(id)", "a b", "A", "../a", "a" * 41, "all"])
def test_only_a_plain_word_is_a_new_model(plan, name):
    assert plan([entry(name)])[0] == {}


def test_what_main_has_removed_since_is_not_new(plan):
    """Nor if the PR names it in an entry of its own."""
    new = entry("new").replace('["new"]', '["new", "gone"]')
    old = [entry("gone"), entry("glm53", OURS, NEW)]
    assert plan([new], old=old)[0] == {"new": ""}


@pytest.mark.parametrize("quote, patch", [('"', ""), ("'", ""), ('"', None)])
def test_a_new_test_runs_with_its_model(plan, quote, patch):
    """If the list is all that the PR changes, too."""
    more = f'        "e2e_tests": ["{SERVER}"],\n'
    glm53 = entry("glm53", OURS, NEW, "test/kernels/test_x.py; id", more=more)
    jobs, _, models = plan([glm53.replace('"', quote), entry("ergo")], patch=patch)
    assert jobs == {"glm53": f"{NEW} {SERVER}"}
    assert "server-accuracy" not in models["glm53"]["checks"]


def test_a_checkpoint_of_another_entry_costs_a_model_nothing(plan):
    """Several models have their checkpoints in one variable."""
    more = f'        "e2e_tests": ["{SERVER}"],\n        "paths": {{"GLM_53_MODEL_PATH": X}},\n'
    new = entry("air", more='        "paths": {"GLM_53_MODEL_PATH": f"{HF}/air"},\n')
    assert plan([entry("glm53", more=more), new])[0] == {"glm53": SERVER, "air": ""}


def test_a_listed_test_that_is_not_there_is_named(plan):
    odd = "test/kernels/test_a-b.py"
    rule = plan([entry("glm53", NEW, odd)], {odd: "added"})[1]["tests"]
    assert rule[0] == "warn" and f"not in the PR: `{NEW}`; not in this run" in rule[1]
    assert rule[1].endswith(f": `{odd}`")


def test_a_test_that_will_not_run_is_named(plan):
    lost, idle = "test/e2e/dir/test_lost.py", "test/kernels/test_idle.py"
    # a server test with a checkpoint that the nodes do not have, a model not in PRs
    more = f'        "e2e_tests": ["{SERVER}"],\n        "paths": {{"NEW_PATH": HF}},\n'
    entries = [entry("glm53", NEW, more=more), entry("deepseek_v4", idle)]
    files = dict.fromkeys([NEW, SERVER, idle, lost], "added")
    jobs, rules, _ = plan(entries, files, head=f"# {lost}\n")
    assert jobs == {"glm53": NEW}
    state, why = rules["tests"]
    assert state == "warn" and f"{LIST}: `{lost}`; not in this run" in why
    assert why.endswith(f": `{SERVER}`, `{idle}`") and NEW not in why


@pytest.mark.parametrize(
    "files, state",
    [
        ({OURS: "removed"}, "warn"),
        ({"test/kernels/check.py": scope.COMMON_KERNEL_TESTS[0]}, "warn"),
        ({NEW: OURS}, "pass"),  # renamed, and in the list
        ({"test/kernels/old.py": "removed", NEW: "added"}, "pass"),
    ],
)
def test_a_test_taken_from_the_ci_is_named(plan, files, state):
    rule = plan([entry("glm53", NEW)], files)[1]["tests"]
    assert rule[0] == state and ("though the CI runs it" in rule[1]) == (
        state == "warn"
    )


def test_the_job_runs_them_after_its_own(tmp_path, monkeypatch):
    # (a copy: the job sets the checkpoints' variables)
    monkeypatch.setattr(os, "environ", {**os.environ, "CI_TESTS": f"{NEW} {SERVER}"})
    args, ours = Namespace(out=tmp_path, checks="", mode="pr"), scope.MODELS["glm53"]
    args.model = "glm53"
    more = {k: [*ours[k], f] for k, f in (("kernel_tests", NEW), ("e2e_tests", SERVER))}
    assert run_model.Run(args).m == ours | more
    assert scope.MODELS["glm53"] is ours and NEW not in ours["kernel_tests"]
    # with the default time for the server tests, not the model's own
    args.model = "qwen38_flash_next"
    assert "server_tests_timeout" in scope.MODELS[args.model]
    assert "server_tests_timeout" not in run_model.Run(args).m


def test_a_new_model_runs_with_the_prs_entry(tmp_path):
    def pr(text):
        (tmp_path / "scripts/ci").mkdir(parents=True, exist_ok=True)
        (tmp_path / LIST).write_text(text)
        return tmp_path

    want = {"packages": ["new"], "kernel_tests": [NEW]}
    # (another entry's set is no JSON)
    src = pr("MODELS = {\n" + entry("new", NEW) + '    "odd": {1},\n}\n')
    assert run_model.own_entry(src, "new") == want
    for text in ("MODELS = {", "MODELS = {}", "import sys; sys.exit('no')"):
        with pytest.raises(SystemExit, match="new: no entry in models.py"):
            run_model.own_entry(pr(text), "new")


def test_a_new_model_is_not_served_without_its_checkpoint(tmp_path, monkeypatch):
    """The job downloads only what the base branch's models.py names."""
    monkeypatch.setattr(os, "environ", {**os.environ})
    new = {"paths": {"NEW_MODEL_PATH": "org/new"}, "recipe": ("new_server", "ARGS")}
    monkeypatch.setitem(run_model.MODELS, "new", new)
    job = run_model.Run(Namespace(out=tmp_path, checks="", mode="pr", model="new"))
    assert job.model_ready() == "checkpoint not on the CI nodes: org/new"


@pytest.mark.parametrize("state", ["pass", "warn"])
def test_a_new_entry_that_does_not_work_fails_its_own_job(tmp_path, monkeypatch, state):
    """And not the report of the others."""
    monkeypatch.setattr(report, "MODELS", dict(report.MODELS))
    speed = {"8": {"median_tpot_ms": 2.0}}
    result = {
        "model": "new",
        "finished": True,
        "checks": {"server-speed": {"state": state, "detail": "", "seconds": 1}},
        "perf": {"base": speed, "on": speed} if state == "pass" else {},
        "entry": {"packages": ["new"], "concurrency": 8},
    }
    (tmp_path / "new").mkdir()
    (tmp_path / "new/result.json").write_text(json.dumps(result))
    got = report.load(tmp_path, "new")
    assert "its entry in models.py does not work" in got["error"]
    assert report.job_summary("new", got)[0] == report.FAIL
