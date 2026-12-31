"""The span assembler's test fault injection (``gfx950/span/span_runtime.py``: ``SGLANG_AMD_MONO_FAULT_INJECT``, the
hook of the fail-stop tests): how the variable is read, and that a build made under it is another kernel -- its own
key and name -- than the served one. The two-request launches written by hand take it through
``gfx950/span/fault.py``, from the same build constant: the same for their key and name, their guard, and the
family's first epoch. No GPU, nothing compiled (the stall itself is ``test/kernels``'). Skipped without FlyDSL; the
template's kernel modules need AITER to import."""

import importlib

import pytest

pytest.importorskip("flydsl")

# the template's runtime, imported here: a host without AITER cannot collect this file
RUNTIME = importlib.import_module("sgl_amd_mono.deepseek_v4.gfx950.span.span_runtime")
ENV = "SGLANG_AMD_MONO_FAULT_INJECT"


def test_the_variable_is_rank_site_after(monkeypatch):
    LR = RUNTIME
    monkeypatch.delenv(ENV, raising=False)
    assert LR.fault_spec() is None
    monkeypatch.setenv(ENV, "")
    assert LR.fault_spec() is None
    monkeypatch.setenv(ENV, "1:23:3")
    assert LR.fault_spec() == (1, 23, 3)
    monkeypatch.setenv(ENV, "2:5")  # no ``after``: from the family's first launch
    assert LR.fault_spec() == (2, 5, 0)


def test_serving_builds_no_stall():
    """The variable is read once, at import, into the one build constant of every launch of the template (the
    assembled ones of either row count, and through ``fault.py`` the ones written by hand); a process that
    never set it (a server) hands the guard no site."""
    import os

    from sgl_amd_mono.deepseek_v4.gfx950.span import assembler, fault

    if os.environ.get(ENV):
        pytest.skip(f"{ENV} is set in this process")
    assert RUNTIME.FAULT is None
    assert assembler.LR is RUNTIME and fault.LR is RUNTIME
    assert fault.key() == () and fault.tag() == ""


def test_a_fault_build_is_its_own_kernel(monkeypatch):
    """The injection is a build constant: in the kernel's key and name, so a fault build never takes a served
    kernel's place (nor its entry of the compile cache); the first epoch's word is past the guard's block."""
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.deepseek_v4.gfx950.span import assembler as L
    from sgl_amd_mono.deepseek_v4.gfx950.span import cross_layer_groups as XL
    from sgl_amd_mono.deepseek_v4.gfx950.span import span_plan as LA
    from sgl_amd_mono.deepseek_v4.gfx950.span import span_runtime as LR

    key = XL.CrossKey()
    gs = XL.cross_groups(key)

    def build():
        return L.assemble(
            gs,
            key,
            XL.cross_placement(gs),
            family=XL.cross_family(),
            tp=key.tp,
            rows=key.rows,
            layout=XL.cross_family_layout(key),
        )

    monkeypatch.setattr(LR, "FAULT", None)  # whatever this process's environment says
    served = build()
    monkeypatch.setattr(LR, "FAULT", (1, 23, 3))
    stalled = build()
    assert "fault" not in served.key and "_fault" not in served.name
    assert stalled.key["fault"] == (1, 23, 3) and "_fault1_23_3_" in stalled.name
    assert stalled.name != served.name and stalled.plan.digest() == served.plan.digest()
    assert guard.GUARD_WORDS <= LR.FAULT_E0_WORD < LA.ARRIVE_WORD


# ---------------------------------------------------------------------------------
# the two-request launches written by hand (post, the draft's FFN): gfx950/span/fault.py
# ---------------------------------------------------------------------------------
def _keyed(launch) -> tuple:
    """The key a launcher closes over (FlyDSL keys a launcher on its closure)."""
    fn = launch.func
    cells = dict(zip(fn.__code__.co_freevars, fn.__closure__))
    return cells["keyed"].cell_contents


def test_a_fault_build_of_a_hand_written_launch_is_its_own_kernel(monkeypatch):
    from sgl_amd_mono.deepseek_v4.gfx950.span import draft_ffn, fault, post_launch
    from sgl_amd_mono.deepseek_v4.gfx950.span import span_runtime as LR

    def built():
        post, _ = post_launch.build_post2(False, True, 8)
        dffn = draft_ffn.build_dffn(12, False, True, 8)
        return (
            post_launch.kernel_name(False, True),
            _keyed(post),
            draft_ffn.kernel_name(12, False, True),
            _keyed(dffn),
        )

    monkeypatch.setattr(LR, "FAULT", None)  # whatever this process's environment says
    served = built()
    assert fault.key() == () and fault.tag() == ""
    assert (served[0], served[2]) == (
        "dsv4_span_post2_s14_h0_b1",
        "dsv4_span_dffn_s12_h0_b1",
    )
    monkeypatch.setattr(LR, "FAULT", (1, 23, 3))
    stalled = built()
    for name in (0, 2):
        assert stalled[name] == served[name] + "_fault1_23_3"
    for key in (1, 3):
        assert stalled[key] == served[key] + (("fault", (1, 23, 3)),)


def test_a_hand_written_launchs_guard_carries_the_stall_and_names_its_sites(
    monkeypatch,
):
    """A served build's guard is ``common.guard.Guard`` as before; a fault build's is the span runtime's, with the
    stall at the site, armed on the rank; its sites are recorded with the part of the launch being traced."""
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.deepseek_v4.gfx950.span import fault
    from sgl_amd_mono.deepseek_v4.gfx950.span import span_runtime as LR

    peers = dict(own=1, peers=2, rank=3, npes=8, flags_offset=64)
    monkeypatch.setattr(fault, "SITES", {})
    monkeypatch.setattr(LR, "FAULT", None)
    with fault.scope("served", 0, **peers):
        g = guard.current()
        fault.at("wob", "wait o")
        assert type(g) is guard.Guard and g.fault_site is None and g.next_site() == 1
    assert guard.current() is None and fault.sites("served") == {}
    monkeypatch.setattr(LR, "FAULT", (1, 23, 3))
    with fault.scope("stalled", 0, **peers):
        g = guard.current()
        assert type(g) is LR.LayerGuard and (g.fault_site, g.fault_after) == (23, 3)
        assert (g._fault_rank, g._rank_now) == (1, 3)
        assert (g.own, g.peers, g.rank, g.npes, g.flags_offset) == (1, 2, 3, 8, 64)
        fault.at("wob", "wait o")
        assert g.next_site() == 1
        fault.at("wob")
        assert g.next_site() == 2
    assert guard.current() is None and LR.current_trace() is None
    assert fault.sites("stalled") == {
        1: {"group": "wob", "label": "wait o"},
        2: {"group": "wob", "label": "in-body"},
    }


def test_a_fault_builds_family_has_its_first_epoch_in_its_epoch_buffer(monkeypatch):
    import torch

    from sgl_amd_mono.deepseek_v4.gfx950.span import fault
    from sgl_amd_mono.deepseek_v4.gfx950.span import span_plan as LA
    from sgl_amd_mono.deepseek_v4.gfx950.span import span_runtime as LR

    epoch = torch.zeros(LA.EPOCH_WORDS, dtype=torch.int32)
    monkeypatch.setattr(LR, "FAULT", None)
    fault.arm(epoch, 77)
    assert not epoch.any()  # a served family: the word stays 0
    monkeypatch.setattr(LR, "FAULT", (1, 23, 3))
    fault.arm(epoch, 77)
    assert int(epoch[LR.FAULT_E0_WORD]) == 77 and int(epoch.count_nonzero()) == 1
