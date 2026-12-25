"""Which models a PR runs, and the review rules its file list alone decides.

    python scripts/ci/scope.py --files files.json --title "PR title" \\
        --pr-dir pr [--models deepseek_v41,glm53] --out scope.json

``files.json`` is the PR's file list as the GitHub API returns it (``pulls/N/files``:
``filename``, ``status``, ``patch``). Reads the PR's tree (``--pr-dir``) for its model
READMEs, its spec registry and its models.py, both of which are parsed; nothing from the
PR runs here. Writes ``scope.json`` (``common`` and the models, each with its checks) and,
under GitHub Actions, the ``matrix`` (the models: a JSON list of {model, checks}, the
checks comma-separated), ``common_checks``, ``has_models``, ``tests`` ({model: the test
files that the PR adds to its, space-separated}, in JSON) and ``title_type`` step outputs.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (  # noqa: E402
    COMMON_KERNEL_TESTS,
    GAIN_TYPES,
    MAX_PACKAGES_MEASURED,
    MODELS,
    SHARED_PATHS,
    checks_for,
)

TITLE = re.compile(r"^\[(\w+)\] ")
OWN_LIST = "scripts/ci/models.py"
# What a PR adds to that list and gets run: a file of `kernel_tests` or `e2e_tests`, and a
# model. Both go into commands on the runner, so they are plain words, and a model has no
# name that means something there (`all`: download every checkpoint).
GPU_TEST = re.compile(r"test/(kernels|e2e)/(\w+/)*test_\w+\.py", re.A)
NEW_MODEL = re.compile(r"(?!(common|all)$)[a-z][a-z0-9_]{0,39}")
# Each is a job of its own on a whole node.
MAX_NEW_MODELS = 2
# The models a PR can run: an entry with "pr": False (models.py) runs only when
# named, in a dispatch's `models`.
PR_MODELS = {k: m for k, m in MODELS.items() if m.get("pr", True)}
# The spec registry. Its tables name each architecture's spec; the rest is shared code.
REGISTRY, TABLES = "sgl_amd_mono/__init__.py", ("SPECS", "IMPLEMENTATIONS")


def package_of(path: str):
    """The model package a path belongs to: sgl_amd_mono/<pkg>/..., or a test of it."""
    parts = Path(path).parts
    if len(parts) > 2 and parts[0] == "sgl_amd_mono":
        return parts[1]
    if len(parts) > 2 and parts[0] == "test":
        name = Path(path).stem
        # test/kernels/<pkg>/..., test/e2e/<pkg>_server.py, test/*/test_<pkg>_*.py:
        # the longest package name that prefixes the file's or its directory's name
        cands = [parts[2] if len(parts) > 3 else "", re.sub(r"^test_", "", name)]
        pkgs = {p for m in MODELS.values() for p in m["packages"]}
        hits = [
            p
            for p in pkgs
            for c in cands
            if c == p or c.startswith(p + "_") or c.startswith(p + ".")
        ]
        return max(hits, key=len) if hits else None
    return None


def before(text: str, patch: str) -> str:
    """A file before the PR: ``text`` with the API's ``patch`` of it undone."""
    new, old, at = text.split("\n"), [], 0
    for line in patch.split("\n"):
        if m := re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", line):
            old += new[at : int(m[1]) - 1]
            at = int(m[1]) - 1
        elif line.startswith("-"):
            old.append(line[1:])
        elif not line.startswith("\\"):  # "\ No newline at end of file"
            old += [] if line.startswith("+") else [new[at]]
            at += 1
    return "\n".join(old + new[at:])


def registry_entries(text: str):
    """The registry's entries, {(implementation, architecture, model type): spec path},
    and the rest of the module, comments aside. Parsed, never run."""
    tree, entries = ast.parse(text), {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if (name := ast.unparse(target)) in TABLES:
                table, node.value = ast.literal_eval(node.value), None
                for impl, t in ({"": table} if name == "SPECS" else table).items():
                    for (arch, model_type), path in t.items():
                        entries[impl, arch, model_type] = path
    return entries, ast.dump(tree)


def registered(files, pr_dir: Path):
    """The architectures whose registry entries a PR changes, and the packages of those
    entries; None if it changes anything else in the registry, or that cannot be told."""
    try:
        f = next(f for f in files if f["filename"] == REGISTRY)
        path, patch = pr_dir / REGISTRY, f["patch"]  # (a large diff has no patch)
        text = b"" if path.is_symlink() else path.read_bytes()
        # a push after this checkout changes the PR's file list, not the checkout
        if hashlib.sha1(b"blob %d\0" % len(text) + text).hexdigest() != f["sha"]:
            raise ValueError("the checkout has another version of it")
        if len(re.findall(r"^[+-]", patch, re.M)) != f["changes"]:
            raise ValueError("its patch is not whole")
        new, rest = registry_entries(text.decode())
        old, rest_before = registry_entries(before(text.decode(), patch))
        changed = old.items() ^ new.items()
        names = {
            n for (_, arch, _), path in changed for n in (arch, path.split(".")[1])
        }
    except Exception as e:
        print(f"{REGISTRY}: {type(e).__name__}: {e}; every model runs")
        return None
    return names if rest == rest_before else None


# Why a model's job has no server-speed or no server-accuracy: the sentence the
# report prints under the job's title.
TESTS_ONLY = (
    "no server-speed or server-accuracy: the served kernels are the base branch's"
)
SPEED_ONLY = "no server-accuracy"


def models_for(files, pr_dir: Path):
    """The models a file list runs: {model: (why, speed, accuracy)}, the last two
    as ``models.checks_for`` takes them. Every model job runs server-startup,
    server-tests, kernel-tests and kernel-speed, and on top of them:

    * its own package code (``sgl_amd_mono/<pkg>/``) changed: server-speed and
      server-accuracy;
    * shared code changed (every model runs, and ``common``), or code changed in
      more than ``MAX_PACKAGES_MEASURED`` model packages (a refactor): server-speed;
    * a registry entry it uses (one of its ``archs``, or of its packages) changed, and
      nothing else in the registry: server-speed;
    * only its tests changed: neither, which would measure the same kernels as
      the base branch.

    ``common`` (unit-tests and the common kernel-tests) also runs when no model changed."""
    # (a renamed file counts for its old path too)
    changed = [f[k] for f in files for k in ("filename", "previous_filename") if k in f]
    code = {
        p for f in changed if f.startswith("sgl_amd_mono/") and (p := package_of(f))
    }
    tests = {p for f in changed if f.startswith("test/") and (p := package_of(f))}

    def changed_in(m, pkgs):
        return ", ".join(sorted(set(m["packages"]) & pkgs))

    models = {
        key: (f"{changed_in(m, tests)} tests changed; {TESTS_ONLY}", False, False)
        for key, m in PR_MODELS.items()
        if set(m["packages"]) & tests
    }
    shared = {f for f in changed if f.startswith(SHARED_PATHS)}
    specs = registered(files, pr_dir) if REGISTRY in shared else set()
    if specs is not None:
        shared.discard(REGISTRY)
        for key, m in PR_MODELS.items():
            if hit := specs & {*m["packages"], *m.get("archs", specs)}:
                why = f"the registered spec of {', '.join(sorted(hit))} changed"
                models[key] = (f"{why}; {SPEED_ONLY}", True, False)
    if shared:
        why = f"shared code changed ({', '.join(sorted(shared)[:3])})"
        models = {k: (f"{why}; {SPEED_ONLY}", True, False) for k in PR_MODELS}
        models["common"] = (why, False, False)
    touched = {key: m for key, m in PR_MODELS.items() if set(m["packages"]) & code}
    pkgs = code & {p for m in touched.values() for p in m["packages"]}
    if len(pkgs) > MAX_PACKAGES_MEASURED:
        why = f"code changed in {len(pkgs)} model packages, more than {MAX_PACKAGES_MEASURED}"
        models.setdefault("common", (why, False, False))
        models.update(
            {
                key: (
                    f"{why}; {SPEED_ONLY}",
                    True,
                    False,
                )
                for key in touched
            }
        )
    else:
        models.update(
            {
                key: (f"{changed_in(m, code)} changed", True, True)
                for key, m in touched.items()
            }
        )
    if models:
        return models
    left_out = sorted(
        k
        for k, m in MODELS.items()
        if k not in PR_MODELS
        and {*m["packages"], *m.get("archs", [])} & (code | tests | specs)
    )
    if left_out:
        why = (
            f"{', '.join(left_out)} not in the PR test (a dispatch with models runs it)"
        )
        return {"common": (why, False, False)}
    return {"common": ("no model in the CI changed", False, False)}


def codeowners_rule(files):
    """The rule: do not modify .github/CODEOWNERS. A new model's added owner line
    (the PR template asks for one) is left to the reviewer; any other edit fails."""
    for f in files:
        if f["filename"] != ".github/CODEOWNERS":
            continue
        if f.get("status") != "modified":
            return "fail", f".github/CODEOWNERS is {f.get('status')}"
        lines = (f.get("patch") or "").splitlines()
        removed = [x for x in lines if x.startswith("-") and not x.startswith("---")]
        if removed:
            return "fail", f"changes existing owner lines: {removed[0][1:].strip()!r}"
        return "warn", "adds owner lines; a maintainer confirms the new model's owner"
    return "pass", "not modified"


def doc_rule(files, pr_dir: Path):
    """Doc: each changed model package explains its files in a README.md."""
    pkgs = sorted(
        {
            Path(f["filename"]).parts[1]
            for f in files
            if f["filename"].startswith("sgl_amd_mono/")
            and len(Path(f["filename"]).parts) > 2
            and Path(f["filename"]).parts[1] != "common"
            and f.get("status") != "removed"
        }
    )
    missing = [
        p for p in pkgs if not (pr_dir / "sgl_amd_mono" / p / "README.md").exists()
    ]
    if not pkgs:
        return "pass", "no model package changed"
    if missing:
        return "warn", f"no README.md in sgl_amd_mono/{{{','.join(missing)}}}"
    return "pass", f"README.md in sgl_amd_mono/{{{','.join(pkgs)}}}"


def own_list(files, pr_dir: Path):
    """The PR's models.py, parsed and never run: ({model: {field: the constants in it, as
    text}}, a function: whether the PR adds this text to the file)."""
    own = {}
    try:
        table = next(
            x.value
            for x in ast.parse((pr_dir / OWN_LIST).read_text()).body
            if isinstance(x, ast.Assign) and getattr(x.targets[0], "id", "") == "MODELS"
        )
        for name, entry in zip(table.keys, table.values):
            if isinstance(name, ast.Constant) and isinstance(entry, ast.Dict):
                own[str(name.value)] = {
                    k.value: [
                        str(x.value) for x in ast.walk(v) if isinstance(x, ast.Constant)
                    ]
                    for k, v in zip(entry.keys, entry.values)
                    if isinstance(k, ast.Constant)
                }
    except Exception as e:  # the PR's to repair: our list runs
        print(f"cannot read the PR's {OWN_LIST}: {type(e).__name__}", file=sys.stderr)
    change = [f for f in files if f["filename"] == OWN_LIST]
    lines = [x for f in change for x in f.get("patch", "").splitlines() if x[:1] == "+"]

    def added(text, then=""):  # (the PR's copy also has what main has removed since)
        word = re.compile(rf"[\"']{re.escape(text)}[\"']{then}")
        # GitHub gives no patch of a file that changes too much
        return change and ("patch" not in change[0] or any(map(word.search, lines)))

    return own, added


def tests_of(entry):
    return [*entry.get("kernel_tests", []), *entry.get("e2e_tests", [])]


def new_tests(key, own, added):
    """The test files that the PR adds to a model of ours, which its job runs too. Server
    tests only if the PR adds no checkpoint to it: the node would not have that."""
    entry, paths = dict(own.get(key, {})), json.dumps(MODELS[key].get("paths", {}))
    if any(x not in paths for x in entry.get("paths", [])):
        entry["e2e_tests"] = []
    ours = tests_of(MODELS[key])
    return [
        f
        for f in tests_of(entry)
        if GPU_TEST.fullmatch(f) and f not in ours and added(f)
    ]


def new_model_rule(files, own, new, models):
    """A model that is new in the PR, or a changed package, that no job of this run has."""
    idle = [k for k in new if k not in models or not NEW_MODEL.fullmatch(k)]
    if idle:
        names = [k if NEW_MODEL.fullmatch(k) else "(not a plain word)" for k in idle]
        return "warn", (
            f"new, but not in this run: {', '.join(names)}. A PR runs {MAX_NEW_MODELS} at "
            'most, and none with `"pr": False`; a dispatch with `models` runs any'
        )
    known = {p for m in MODELS.values() for p in m["packages"]} | {"common"}
    known |= {p for k in new for p in own[k].get("packages", [])}
    pkgs = sorted(
        {
            Path(f["filename"]).parts[1]
            for f in files
            if f["filename"].startswith("sgl_amd_mono/")
            and len(Path(f["filename"]).parts) > 2
            and f.get("status") != "removed"
        }
        - known
    )
    if not pkgs:
        return "pass", "every changed model package is in the CI"
    return (
        "warn",
        f"not in the CI: sgl_amd_mono/{{{','.join(pkgs)}}}. Add its entry to {OWN_LIST}: "
        "this PR's test then runs it",
    )


def tests_rule(files, pr_dir: Path, own, added, run):
    """The GPU test files the PR adds, to the tree or to a list, and those it takes from
    the CI. ``run``: the files that the jobs of this run have."""
    ours = {f for m in MODELS.values() for f in tests_of(m)} | {*COMMON_KERNEL_TESTS}
    listed = {f for e in own.values() for f in tests_of(e)}
    new, gone = [f for f in listed if f not in ours and added(f)], []
    for f in files:
        name, status = f["filename"], f.get("status")
        if status in ("added", "renamed", "copied") and GPU_TEST.fullmatch(name):
            new.append(name)
        if status == "removed" or status == "renamed" and name not in listed:
            gone.append(f.get("previous_filename", name))
    new = sorted({*new})
    lost = [f for f in new if not (pr_dir / f).is_file()]
    notes = {
        f"in no model's list of {OWN_LIST}": [f for f in new if f not in listed],
        "listed, but not in the PR": lost,
        "not in this run (its model has no job, it needs a checkpoint new in the PR, or it "
        "has no plain name)": [
            f for f in new if f in listed and f not in run and f not in lost
        ],
        "removed or renamed, though the CI runs it": [f for f in gone if f in ours],
    }
    if any(notes.values()):
        return "warn", "; ".join(
            f"{what}: " + ", ".join("`{}`".format(f.replace("`", "'")) for f in names)
            for what, names in notes.items()
            if names
        )
    return "pass", f"{len(new)} added, all in this run" if new else "none added"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--pr-dir", required=True)
    ap.add_argument("--models", default="", help="comma-separated: run these instead")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = json.loads(Path(args.files).read_text())
    own, added = own_list(files, Path(args.pr_dir))
    new = [k for k in own if k not in MODELS and added(k, ":")]
    plain = [k for k in new if NEW_MODEL.fullmatch(k)]
    if args.models.strip():
        keys = [k.strip() for k in args.models.split(",") if k.strip()]
        unknown = [k for k in keys if k not in [*MODELS, *plain, "common"]]
        if unknown:
            sys.exit(f"unknown models {unknown}; known: common, {sorted(MODELS)}")
        models = {k: ("requested", True, True) for k in keys}
    else:
        models = models_for(files, Path(args.pr_dir))
        for k in PR_MODELS:
            if new_tests(k, own, added):
                why = f"the PR adds to its tests; {TESTS_ONLY}"
                models.setdefault(k, (why, False, False))
        mine = [k for k in plain if own[k].get("pr") != ["False"]]
        for k in mine[:MAX_NEW_MODELS]:
            models[k] = ("it is new in this PR, which has its entry", True, True)
    # every run tests `common` first, as a job of its own
    models.setdefault("common", ("every PR runs it before its models", False, False))
    models = {
        k: {"why": why, "checks": checks_for(k, "pr", speed, accuracy)}
        for k, (why, speed, accuracy) in models.items()
    }
    m = TITLE.match(args.title)
    title_type = m.group(1) if m else ""
    tests = {k: new_tests(k, own, added) for k in models if k in MODELS}
    run = {f for fs in tests.values() for f in fs}
    for k in {*models} - {"common"}:
        run |= {*tests_of(MODELS.get(k) or own[k])}
    scope = {
        "models": models,
        "title_type": title_type,
        "needs_gain": title_type in GAIN_TYPES,
        "rules": {
            "codeowners": codeowners_rule(files),
            "doc": doc_rule(files, Path(args.pr_dir)),
            "new_model": new_model_rule(files, own, new, models),
            "tests": tests_rule(files, Path(args.pr_dir), own, added, run),
        },
        "files": len(files),
    }
    Path(args.out).write_text(json.dumps(scope, indent=2))
    print(json.dumps(scope, indent=2))
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a") as f:
            # the model jobs; `common` is a job of its own, before them
            matrix = [
                {"model": k, "checks": ",".join(v["checks"])}
                for k, v in sorted(models.items())
                if k != "common"
            ]
            f.write(f"matrix={json.dumps(matrix)}\n")
            f.write(f"common_checks={','.join(models['common']['checks'])}\n")
            f.write(f"has_models={str(bool(matrix)).lower()}\n")
            f.write(f"tests={json.dumps({k: ' '.join(v) for k, v in tests.items()})}\n")
            f.write(f"title_type={title_type}\n")


if __name__ == "__main__":
    main()
