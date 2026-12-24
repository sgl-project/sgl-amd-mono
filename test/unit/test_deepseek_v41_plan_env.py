"""The gfx1250 width plan reads no YF_* variable: the TP4 and TP8 c1 setups are its defaults (TP_DEFAULTS), and a
stale YF_* setting from an old recipe changes no build parameter, key or lflags switch."""

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

# a former switch of each kind: a recipe knob, a dropped one, a tuned vendored value, an lflags switch
STALE = {
    "YF_D_EARLY": "0",
    "YF_POLLSW": "7",
    "YF_XLAMP": "0",
    "YF_ROUTER_LL": "1",
    "YF_POSTPF_MAX": "96",
    "YF_RDIAG": "1",
    "YF_UETSW": "0",
    "YF_CN_CONST": "0",
}


def _plans(tp):
    return [WP.resolve(6, 5, part=part, tp=tp) for part in ("target", "draft")]


@pytest.mark.parametrize("tp", [4, 8])
def test_stale_yf_variables_change_nothing(monkeypatch, tp):
    want = [(p.key(), p.proc) for p in _plans(tp)]
    sw = [WP.lflags_switches(ly, 40, 3) for ly in range(43)]
    for k, v in STALE.items():
        monkeypatch.setenv(k, v)
    assert [(p.key(), p.proc) for p in _plans(tp)] == want
    assert [WP.lflags_switches(ly, 40, 3) for ly in range(43)] == sw


def test_only_the_build_env_and_the_stamps_hook_read_the_environment():
    envs = {k.name: k.env for k in WP.KNOBS if k.env}
    assert envs == {
        "xnack_cg": "LLVM_GFX1250_ANY_XNACK_CODEGEN",
        "lstamp_idx": "SGLANG_AMD_MONO_LAYER_STAMPS_INDEX",
    }


def test_the_tp_defaults_are_the_measured_c1_setups():
    p4, p8 = WP.params_from(tp=4), WP.params_from(tp=8)
    assert p4["pollsw"] == 1 and not any(
        p4[k]
        for k in (
            "draft_noah",
            "target_noah",
            "xlamp",
            "tkpr",
            "rasm",
            "rpollth",
            "dtag",
        )
    )
    assert p8["pollsw"] == 3 and p8["rpollth"] == 150
    assert all(
        p8[k] for k in ("draft_noah", "target_noah", "xlamp", "tkpr", "rasm", "dtag")
    )
