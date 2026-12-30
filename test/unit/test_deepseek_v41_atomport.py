"""The atomport knobs of the gfx1250 step (ROCm/ATOM #4622's TP8 c1 settings):

- ``overrides.SERVE_MAX_ROWS``: the serve rows the receive buffer, scratch and request tables are laid out for.
  Unset, every layout stays the 96-row one. 6 gives the c1 layout (TP8: two 24 MiB receive halves, ATOM's RECV_HALF);
  12 fits at TP4 only. dims and the width plan read the same value.
- the cluster rotation vote of the runner, its only path: the step is built with rotation. The class of a launch comes
  from its CTA start stamps, and the rotation is ``(-class) % 4``."""

import inspect
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("flydsl")
torch = pytest.importorskip("torch")

from sgl_amd_mono.deepseek_v41.gfx1250 import runner as RN  # noqa: E402

PROBE = (
    "from sgl_amd_mono.deepseek_v41.gfx1250 import overrides\n"
    "overrides.TP, overrides.SERVE_MAX_ROWS = {tp}, {rows}\n"
    "from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D, step as M, rows as R\n"
    "from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP\n"
    "from sgl_amd_mono.deepseek_v41.gfx1250 import runner as RN\n"
    "print(D.SERVE_MAX_ROWS, WP.SERVE_MAX_ROWS, D.T_MAX, R.TPTG(), M.RECV_HALF, M.IXR_BYTES,"
    " RN.recv_bytes(M.STOP_OFF, M.IXR_OFF))\n"
)


def _probe(tp, rows):
    p = subprocess.run(
        [sys.executable, "-c", PROBE.format(tp=tp, rows=rows)],
        capture_output=True,
        text=True,
    )
    return p.returncode, p.stdout.split(), p.stderr


# TP8: 32 slots, each with 8192 words more for the one-request width's Lamport units (rows.XLW)
@pytest.mark.parametrize(
    "tp,words,half", [(4, 278528, 76 << 20), (8, 278528 + 8192, 154 << 20)]
)
def test_default_layout(tp, words, half):
    rc, out, err = _probe(tp, None)
    assert rc == 0, err
    assert list(map(int, out[:5])) == [96, 96, 96, words, half]


@pytest.mark.parametrize("tp,rows", [(4, 6), (4, 12), (8, 6)])
def test_c1_layout(tp, rows):
    rc, out, err = _probe(tp, rows)
    assert rc == 0, err
    v = list(map(int, out))
    assert v[:4] == [rows, rows, 48, 40960]
    # the c1 half: TP x 4 slots of 40960 16-byte words, then the 2 MB tail (TP8: 2 MB x 2) -- ATOM's TP8 RECV_HALF is 24 MiB
    assert v[4] == 4 * tp * 40960 * 16 + (2 << 20) * max(1, tp // 4)
    if tp == 8:
        assert v[4] == 25165824
    assert v[5] == (rows + 24) * 512 * 8


def test_tp8_12_rows_refused():
    rc, _, err = _probe(8, 12)
    assert rc != 0 and "draft-context slots" in err


def test_rotation_vote_is_the_only_path():
    assert not hasattr(RN, "rotation_mode") and not hasattr(RN, "ROTATION_ENV")
    src = inspect.getsource(RN.StepRunner)
    assert "rotate=True," in src and "self._rotation" not in src
    assert "for rot in range(ROT_N):" in src


def _stamps(late_first, skew=50, seed=0):
    """CTA start stamps (by hardware index) whose cluster groups late_first .. late_first + 3 (mod 8) start skew ticks late."""
    g = np.random.default_rng(seed)
    a = 1_000_000 + g.integers(0, 5, 256)
    for cl in range(16):
        if (cl % 8 - late_first) % 8 < 4:
            a[cl * 16 : cl * 16 + 16] += skew
    return a.astype(np.int32)


@pytest.mark.parametrize("c", range(8))
def test_rotation_class(c):
    assert RN.rotation_class(_stamps(c)) == c
    z = _stamps(c)
    z[7] = 0
    assert RN.rotation_class(z) is None


def test_rotation_class_wraps():
    a = (
        _stamps(3).astype(np.int64) + (1 << 32) - 1_000_020
    )  # the low word wraps inside the launch
    assert RN.rotation_class((a & 0xFFFFFFFF).astype(np.uint32).view(np.int32)) == 3


def test_vote():
    v = RN.RotationVote(0)
    v.begin(("a",))
    for c in (5, 1, 5):  # classes 5, 1, 5 -> 1, 1, 1 mod 4: three alike decide
        v.add(_stamps(c))
    assert v.left == 0 and v.rot == (-1) % 4 == 3 and v.changes == 1
    v.add(_stamps(2))  # decided: later launches do not vote
    assert v.rot == 3 and v.history == [1, 1, 1]
    v.begin(("a",))  # the same request: no new vote
    assert v.left == 0
    v.begin(
        ("b",)
    )  # a new request votes again; 5 votes without 3 alike: the most frequent, first in 0..3 order
    for c in (0, 1, 2, 3, 0):
        v.add(_stamps(c))
    assert (
        v.history == [0, 1, 2, 3, 0] and v.left == 0 and v.rot == 0 and v.changes == 2
    )
