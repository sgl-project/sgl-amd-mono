# SPDX-License-Identifier: Apache-2.0
"""What ``common.arch`` reads for a target named in the environment (a compile-only
build on a host without the GPU), on CPU: the name, the ISA flags, the wave size and
the resident grid."""

import importlib.util

import pytest

from sgl_amd_mono.common import arch as live

_READS = (
    "SGLANG_AMD_MONO_ARCH",
    "FLYDSL_COMPILE_ARCH",
    "FLYDSL_GPU_ARCH",
    "SGLANG_AMD_MONO_BLOCKS",
    "SGLANG_AMD_MONO_NO_XCNT",
)


def _arch(monkeypatch, **env):
    """A private copy of the module, imported under ``env`` alone: the package's own
    keeps what it read when it was imported."""
    for var in _READS:
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    spec = importlib.util.spec_from_file_location("arch_under_test", live.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["gfx942", "gfx942:sramecc+:xnack-"])
def test_gfx942_is_wave64_on_the_grid_of_256(monkeypatch, name):
    a = _arch(monkeypatch, SGLANG_AMD_MONO_ARCH=name)
    assert a.ARCH == "gfx942"
    assert a.GFX942 and not a.GFX1250
    assert (a.WAVE, a.BLOCKS) == (64, 256)
    assert not a.NO_XCNT


@pytest.mark.parametrize("name", ["gfx940", "gfx941:sramecc+:xnack-"])
def test_the_other_gfx94_targets_take_gfx942s_forms(monkeypatch, name):
    # the same ISA family: SGLang too tells MI300 by "gfx94" in the card's name
    a = _arch(monkeypatch, SGLANG_AMD_MONO_ARCH=name)
    assert a.ARCH == name.split(":")[0]
    assert a.GFX942 and not a.GFX1250
    assert (a.WAVE, a.BLOCKS, a.LDS_BYTES) == (64, 256, 65536)


def test_gfx942_needs_no_device_to_size_its_grid(monkeypatch):
    # gfx1250 sizes its grid from the device; gfx942 and gfx950 never ask for one
    a = _arch(monkeypatch, SGLANG_AMD_MONO_ARCH="gfx942")
    assert a._device.cache_info().currsize == 0


def test_the_variable_flydsl_reads_names_gfx942_too(monkeypatch):
    a = _arch(monkeypatch, FLYDSL_GPU_ARCH="gfx942")
    assert a.ARCH == "gfx942" and a.GFX942


def test_flydsls_compile_target_names_gfx942_too(monkeypatch):
    a = _arch(monkeypatch, FLYDSL_COMPILE_ARCH="gfx942")
    assert a.ARCH == "gfx942" and a.GFX942
    # what a build is compiled for comes before what the device is
    a = _arch(monkeypatch, FLYDSL_COMPILE_ARCH="gfx942", FLYDSL_GPU_ARCH="gfx950")
    assert a.ARCH == "gfx942" and a.GFX942


def test_the_grid_override_holds_on_gfx942(monkeypatch):
    a = _arch(monkeypatch, SGLANG_AMD_MONO_ARCH="gfx942", SGLANG_AMD_MONO_BLOCKS="64")
    assert a.BLOCKS == 64


def test_gfx950_is_not_gfx942(monkeypatch):
    a = _arch(monkeypatch, SGLANG_AMD_MONO_ARCH="gfx950")
    assert not a.GFX942 and not a.GFX1250
    assert (a.WAVE, a.BLOCKS) == (64, 256)


def test_gfx1250_is_not_gfx942(monkeypatch):
    a = _arch(monkeypatch, SGLANG_AMD_MONO_ARCH="gfx1250", SGLANG_AMD_MONO_BLOCKS="320")
    assert a.GFX1250 and not a.GFX942
    assert (a.WAVE, a.BLOCKS) == (32, 320)


@pytest.mark.parametrize(
    "name,lds", [("gfx942", 65536), ("gfx950", 163840), ("gfx1250", 327680)]
)
def test_a_workgroup_past_the_targets_lds_is_refused(monkeypatch, name, lds):
    a = _arch(monkeypatch, SGLANG_AMD_MONO_ARCH=name, SGLANG_AMD_MONO_BLOCKS="256")
    assert a.LDS_BYTES == lds
    a.check_lds(lds)
    with pytest.raises(ValueError, match=f"{name}: a workgroup needs {lds + 4} bytes"):
        a.check_lds(lds + 4)
