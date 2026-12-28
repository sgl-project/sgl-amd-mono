# SPDX-License-Identifier: Apache-2.0
"""scripts/ci: the long-context benchmarks, long_context.py's KL and its verdict."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import long_context  # noqa: E402
import run_model  # noqa: E402
from models import EVALS, KL_LOSS, KL_ROW_LOSS, MODELS, evals_for  # noqa: E402
from report import accuracy_result  # noqa: E402

TOKENS = 1000


@pytest.fixture
def server(monkeypatch):
    """A server whose decode gives a token the logprob its place and id have, and whose
    prefill is 0.1 off in the first answer and 0.3 in the second."""
    state = SimpleNamespace(decoded=long_context.NEW_TOKENS, hit=TOKENS + 300)
    state.shift = state.other = state.far = 0

    def logprob(at, token):
        return -((at * 7 + token) % 13) / 10

    def generate(url, input_ids, new_tokens, logprob_start_len):
        if new_tokens:
            out = []
            for prompt in input_ids:
                ids = [(len(prompt) + i) % 97 for i in range(state.decoded)]
                lps = [
                    [logprob(len(prompt) + i, t) - state.far, t + state.other]
                    for i, t in enumerate(ids)
                ]
                hit = state.hit if len(prompt) > TOKENS else 0
                meta = {"output_token_logprobs": lps, "cached_tokens": hit}
                out.append({"output_ids": ids, "meta_info": meta})
            return out
        first = range(TOKENS, TOKENS + long_context.NEW_TOKENS)
        second = range(len(input_ids) - long_context.NEW_TOKENS, len(input_ids))
        lps = [[None, input_ids[logprob_start_len]]]
        for at in range(logprob_start_len + 1, len(input_ids)):
            off = 0.1 * (at in first) + 0.3 * (at in second)
            token = input_ids[at - state.shift]
            lps.append([logprob(at, token) + off, token])
        return {"meta_info": {"input_token_logprobs": lps}}

    monkeypatch.setattr(long_context, "generate", generate)
    monkeypatch.setattr(long_context, "flush", lambda url: None)
    text = [i % 50 for i in range(TOKENS + long_context.FOLLOW)]
    monkeypatch.setattr(long_context, "documents", lambda *a: [text] * a[2])
    return state


def measured(tmp_path, monkeypatch, *flags):
    out = tmp_path / "kl.json"
    args = ["--base-url", "url", "--model", "m", "--prompts", f"{TOKENS}:4:2"]
    argv = ["long_context.py", *args, "--out", str(out), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    long_context.main()
    return json.loads(out.read_text())


def test_each_answer_is_compared_with_its_own_tokens(server, tmp_path, monkeypatch):
    fresh = pytest.approx(math.exp(0.1) - 1.1)
    cached = pytest.approx(math.exp(0.3) - 1.3)
    # two rows of the batch, two prompts in each
    got = measured(tmp_path, monkeypatch)
    assert got == {
        f"{TOKENS} fresh": [[fresh] * 2] * 2,
        f"{TOKENS} cached": [[cached] * 2] * 2,
    }
    server.hit = 0
    got = measured(tmp_path, monkeypatch, "--no-prefix-cache")
    assert [*got] == [f"{TOKENS} fresh"]


@pytest.mark.parametrize(
    "broken, error",
    [
        ({"decoded": 10}, "10 tokens decoded"),  # an aborted request
        ({"other": 1}, "tokens decoded"),  # logprobs of other tokens
        ({"far": 1000}, "not finite"),
        ({"hit": TOKENS}, "not from the prefix cache"),
        ({"shift": 1}, "scored other tokens"),
    ],
)
def test_what_was_not_measured_is_an_error(
    server, tmp_path, monkeypatch, broken, error
):
    vars(server).update(broken)
    with pytest.raises(SystemExit, match=error):
        measured(tmp_path, monkeypatch)


# {length and pass: the KLs of each row of the batch}
OFF = {"90000 fresh": [[0.004, 0.02], [0.01, 0.03]], "90000 cached": [[0.01] * 2] * 2}


def judged(on, off=OFF):
    same = {"score": 0.9, "per_question": {"0": 1.0}}
    acc = {
        side: {n: same for n in evals_for(MODELS["deepseek_v41"], "pr")}
        | {"prefill_kl": {"score": 0.01, "kl": kl}}
        for side, kl in (("on", on), ("off", off))
    }
    return accuracy_result("deepseek_v41", {"mode": "pr", "accuracy": acc})


def times(x, row=None):
    """OFF with the cached KLs ``x`` times as high, in ``row`` alone if given."""
    rows = OFF["90000 cached"]
    rows = [[v * (x if row in (None, i) else 1) for v in r] for i, r in enumerate(rows)]
    return {**OFF, "90000 cached": rows}


@pytest.mark.parametrize(
    "on, expected",
    [
        (times(KL_LOSS - 0.1), "pass"),
        (times(KL_LOSS + 0.1), "fail"),
        # one row of the batch: 2.4 times on the whole
        (times(KL_ROW_LOSS - 0.1, row=1), "pass"),
        (times(KL_ROW_LOSS + 0.1, row=1), "fail"),
        (times(math.nan, row=1), "fail"),
        # not the same prompts
        ({**OFF, "90000 cached": [[0.01] * 2]}, "fail"),
        ({"90000 fresh": OFF["90000 fresh"]}, "fail"),
    ],
)
def test_the_kl_of_each_length_and_pass_is_judged(on, expected):
    state, text = judged(on)
    assert state == expected
    if state == "fail":
        assert text.startswith("prefill_kl: ")
    else:
        assert "90000 fresh 1.0× (a row 1.0×), 90000 cached 2." in text


def test_a_kl_near_zero_is_no_loss():
    off = {"90000 cached": [[0.00001] * 2] * 2}
    assert judged({"90000 cached": [[0.001] * 2] * 2}, off)[0] == "pass"


def test_a_reference_on_other_questions_is_not_read(tmp_path, monkeypatch):
    path = tmp_path / "ruler2.json"
    monkeypatch.setattr(run_model.Run, "monokernel_off_ref_path", lambda *_: path)
    args = SimpleNamespace(model="common", mode="pr", checks="", out=tmp_path / "out")
    for asked, found in (("pqr", ["ruler2"]), ("pqx", []), ("pq", [])):
        run = run_model.Run(args)
        scores = {"score": 1.0, "per_question": dict.fromkeys(asked, 1.0)}
        run.result["accuracy"] = {"on": {"ruler2": scores}}
        off = {"score": 1.0, "per_question": dict.fromkeys("pqr", 1.0)}
        path.write_text(json.dumps(off))
        assert run.read_monokernel_off_ref(["ruler2"]) == found


def test_other_arguments_or_another_script_have_a_reference_of_their_own(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DEEPSEEK_V41_FLASH_MODEL_PATH", "")  # Run sets it
    monkeypatch.setattr(run_model, "NUM_EXAMPLES", None)
    args = SimpleNamespace(model="deepseek_v41", mode="pr", checks="", pr=ROOT)
    args.out, args.cache = tmp_path / "out", tmp_path
    run = run_model.Run(args)
    names = ("gsm8k", "prefill_kl", "ruler2")
    paths = {n: run.monokernel_off_ref_path(n) for n in names}
    (tmp_path / "long_context.py").write_text("NEW_TOKENS = 1024")
    monkeypatch.setattr(run_model, "LONG_CONTEXT", tmp_path / "long_context.py")
    longer = ["--ruler2-seq-len", "200000"]
    monkeypatch.setitem(EVALS, "ruler2", {"args": longer, "gate": True})
    new = {n for n in names if run.monokernel_off_ref_path(n) != paths[n]}
    assert new == {"prefill_kl", "ruler2"}


def test_a_part_of_a_point_is_not_a_right_answer(tmp_path):
    rows = [{"id": i, "is_correct": x} for i, x in enumerate((1.0, True, 0.7, 0.0))]
    (tmp_path / "output-rs0.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert [*run_model.per_question(tmp_path).values()] == [1, 1, 0, 0]


def test_the_benchmarks_fit_the_context():
    # Qwen3.5's recipe serves 131072 tokens, Qwen3.8-Flash-Next's checkpoint 262144
    limit = {"qwen35_a17b_fp8": 131072, "qwen38_flash_next": 262144}
    for key, m in MODELS.items():
        if "prefill_kl" not in m.get("evals", []):
            continue
        args = run_model.eval_args(m, "prefill_kl")
        plan = [b for a, b in zip(args, args[1:]) if a == "--prompts"][-1]
        longest = max(int(part.split(":")[0]) for part in plan.split(","))
        room = 2 * long_context.NEW_TOKENS + long_context.FOLLOW
        assert longest + room <= limit.get(key, 1 << 20), key
    args = EVALS["ruler2"]["args"]
    asked = int(args[args.index("--ruler2-seq-len") + 1]) + int(args[1])
    assert asked <= min(limit.values())
