# SPDX-License-Identifier: Apache-2.0
"""The PR test tests the PR merged into its base branch (scripts/ci/merge_pr.sh), and a
PR that conflicts with it gets a report of its own (scope.py, report.py)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

CI = Path(__file__).resolve().parents[2] / "scripts/ci"
sys.path.insert(0, str(CI))
import scope  # noqa: E402


def git(repo, *args):
    cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", repo, *args]
    return subprocess.run(
        cmd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A repository whose branches change a file of two parts: commit(branch, part=line)."""
    path = tmp_path / "repo"
    git(tmp_path, "init", "-q", "-b", "main", path)

    def commit(branch, start=None, **lines):
        if start:
            git(path, "switch", "-q", "-c", branch, start)
        else:
            git(path, "switch", "-q", branch)
        file = path / "a file.py"
        parts = dict(x.split("=") for x in file.read_text().split()) if start else {}
        parts = {"top": "0", "end": "0"} | parts | lines
        gap = "\n" * 9
        file.write_text(f"top={parts['top']}{gap}end={parts['end']}\n")
        git(path, "add", "-A")
        git(path, "commit", "-q", "-m", branch)
        return git(path, "rev-parse", "HEAD")

    (path / "a file.py").write_text("")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "first")
    commit.path, commit.first = path, git(path, "rev-parse", "HEAD")
    return commit


def merge(repo, tmp_path, base, pr):
    """merge_pr.sh: (its exit code, its output, the merged file)."""
    to = tmp_path / "merged"
    cmd = ["bash", CI / "merge_pr.sh", to, repo.path, base, pr]
    done = subprocess.run(cmd, capture_output=True, text=True)
    return done.returncode, done.stdout, (to / "a file.py").read_text().split()


def test_the_pr_gets_what_main_has_since(repo, tmp_path):
    repo("main")
    pr = repo("pr", start="main", end="pr")
    git(repo.path, "switch", "-q", "main")
    main = repo("main", top="main", end="0")
    assert merge(repo, tmp_path, main, pr) == (0, "", ["top=main", "end=pr"])


def test_a_pr_ahead_of_main_and_main_itself_stay_as_they_are(repo, tmp_path):
    main = repo("main")
    pr = repo("pr", start="main", end="pr")
    assert merge(repo, tmp_path / "ahead", main, pr)[2] == ["top=0", "end=pr"]
    assert merge(repo, tmp_path / "nightly", main, main)[2] == ["top=0", "end=0"]


def test_a_conflict_is_not_a_failure(repo, tmp_path):
    repo("main")
    pr = repo("pr", start="main", end="pr")
    main = repo("main", end="main")
    code, files, _ = merge(repo, tmp_path, main, pr)
    assert (code, files) == (3, "a file.py\n")
    # but a commit that is not there is one
    done = subprocess.run(
        ["bash", CI / "merge_pr.sh", tmp_path / "x", repo.path, main, "0" * 40]
    )
    assert done.returncode not in (0, 3)


def test_a_conflict_of_directories_is_one_too(tmp_path):
    """main split a directory in two, and the PR adds a file to it: git names no file."""
    path = tmp_path / "repo"
    git(tmp_path, "init", "-q", "-b", "main", path)

    def commit(*moves):
        for a, b in moves:
            (path / b).parent.mkdir(exist_ok=True)
            (path / a).rename(path / b) if a else (path / b).write_text(b * 99)
        git(path, "add", "-A")
        git(path, "commit", "-q", "-m", "x")
        return git(path, "rev-parse", "HEAD")

    commit(("", "z/b"), ("", "z/c"))
    git(path, "switch", "-q", "-c", "pr")
    pr = commit(("", "z/d"))
    git(path, "switch", "-q", "main")
    main = commit(("z/b", "y/b"), ("z/c", "w/c"))
    cmd = ["bash", CI / "merge_pr.sh", tmp_path / "merged", path, main, pr]
    done = subprocess.run(cmd, capture_output=True, text=True)
    assert (done.returncode, done.stdout) == (3, "")
    assert scope.merge_rule("`main`", [])[0] == "fail"


def test_no_hook_of_the_pr_runs(repo, tmp_path):
    """However the host's git is set up."""
    (tmp_path / ".gitconfig").write_text("[core]\n\thooksPath = hooks\n")
    main = repo("main")
    git(repo.path, "switch", "-q", "-c", "pr")
    for name in ("post-checkout", "post-merge", "pre-merge-commit"):
        (repo.path / "hooks").mkdir(exist_ok=True)
        (repo.path / "hooks" / name).write_text(f"#!/bin/sh\ntouch {tmp_path}/ran\n")
        (repo.path / "hooks" / name).chmod(0o755)
    pr = repo("pr", end="pr")
    git(repo.path, "switch", "-q", "main")
    main = repo("main", top="main")
    cmd = ["bash", CI / "merge_pr.sh", tmp_path / "merged", repo.path, main, pr]
    env = {**os.environ, "HOME": str(tmp_path)}
    subprocess.run(cmd, env=env, capture_output=True, check=True)
    assert (tmp_path / "merged/hooks/post-merge").exists()
    assert not (tmp_path / "ran").exists()


def report(tmp_path, conflicts):
    """The plan's scope of a PR of glm53 and the report's text, with no results."""
    (tmp_path / "files.json").write_text(
        json.dumps([{"filename": "sgl_amd_mono/glm53/spec.py", "status": "modified"}])
    )
    (tmp_path / "conflicts.txt").write_text(conflicts)
    (tmp_path / "out").write_text("")
    conflicts = "conflicts.txt" if conflicts else ""
    base = "`main` at `1234567` (2026-12-25)"
    cmd = (
        "scope.py --files files.json --title [Fix] --pr-dir . --out scope.json".split()
    )
    cmd += ["--base", base, "--conflicts", conflicts]
    env = {"GITHUB_OUTPUT": str(tmp_path / "out")}
    cmd[0] = CI / cmd[0]
    subprocess.run([sys.executable, *cmd], cwd=tmp_path, env=env, check=True)
    cmd = [sys.executable, CI / "report.py", "--scope", "scope.json", "--results", "r"]
    done = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    out = dict(x.split("=", 1) for x in (tmp_path / "out").read_text().splitlines())
    assert done.returncode == 1
    return out, done.stdout


def test_the_report_says_which_main_was_tested(tmp_path):
    out, text = report(tmp_path, "")
    assert out["common_checks"] and "glm53" in out["matrix"]
    row = next(x for x in text.splitlines() if "PR check: Merge" in x)
    assert "pass" in row and "merged into `main` at `1234567` (2026-12-25)" in row


def test_a_conflict_does_not_look_like_a_failed_test(tmp_path):
    out, text = report(tmp_path, "a file.py\nb`.py\n")
    # no job starts
    assert (out["common_checks"], out["has_models"]) == ("", "false")
    title = next(x for x in text.splitlines() if x.startswith("## "))
    assert "not run, the PR has conflicts" in title and "fail" not in title
    assert (
        "conflicts with `main` at `1234567` (2026-12-25) in `a file.py`, `b'.py`"
        in text
    )
