# SPDX-License-Identifier: Apache-2.0
"""The guard bytes of the MiniMax-M3.1 gfx942 kernel tests (``minimax_m31/
gfx942_guard.py``), on CPU: the fence's self-test, where a stand-in for a launch writes
where it is told. A byte written past a buffer's end, before its start or into a gap of
a scratch layout is caught with its place and its distances; a look ahead of the
self-proof, of a launch on another buffer or with no address, of one that tags no flag,
of a guard registered since the self-proof or compared short, of a launch that raised is
not checked; a run with another count of looks than it announced, with a write outside
or with no self-proof fails in the ledger."""

import subprocess
import sys
from pathlib import Path

GUARD = Path(__file__).with_name("minimax_m31") / "gfx942_guard.py"
# the self-test's expectations: a self-test that left one out is no pass, and one
# added to it is one more here
EXPECTATIONS = 27


def test_the_fence_passes_its_self_test_on_cpu_tensors():
    done = subprocess.run(
        [sys.executable, str(GUARD), "--selftest"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    said = done.stdout + done.stderr
    assert done.returncode == 0, said
    lines = done.stdout.splitlines()
    assert lines and lines[-1] == "GUARD SELFTEST PASS", said
    assert not [ln for ln in lines if ln.startswith("GUARD FAIL")], said
    assert sum(ln.startswith("GUARD ok ") for ln in lines) == EXPECTATIONS, said
