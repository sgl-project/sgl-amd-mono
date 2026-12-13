# SPDX-License-Identifier: Apache-2.0
import inspect
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from sgl_amd_mono.common.hot_reload import candidate_forward, select_builder, snapshot
from sgl_amd_mono.kimi_k31.hot_reload import layout


def _builder(name, regions=("scratch", "peer")):
    def build(rows, *, opt):
        return (name, rows, opt), SimpleNamespace(regions=regions)

    return build


def test_only_the_requested_launch_changes():
    kda, dsa = _builder("kda"), _builder("dsa")
    edited = _builder("edited")

    def original(rows, *, opt):
        return tuple(select_builder(f)(rows, opt=opt)[0] for f in (kda, dsa))

    candidate = candidate_forward(original, kda, edited, layout=layout)
    assert inspect.signature(candidate) == inspect.signature(original)
    assert candidate(12, opt=3) == (("edited", 12, 3), ("dsa", 12, 3))
    assert original(12, opt=3) == (("kda", 12, 3), ("dsa", 12, 3))


def test_refuse_layout_change_and_restore_on_failure():
    base = _builder("kda")

    def original():
        return select_builder(base)(12, opt=0)[0]

    candidate = candidate_forward(
        original, base, _builder("bad", ("peer", "scratch")), layout=layout
    )
    with pytest.raises(ValueError, match="layout"):
        candidate()
    assert original() == ("kda", 12, 0)


def test_nested_and_concurrent_forwards():
    base, outer, inner = map(_builder, ("base", "outer", "inner"))

    def call():
        return select_builder(base)(24, opt=0)[0][0]

    def check():
        assert call() == "outer"
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(call).result() == "base"
        assert candidate_forward(call, base, inner, layout=layout)() == "inner"
        assert call() == "outer"

    candidate_forward(check, base, outer, layout=layout)()
    assert call() == "base"


@pytest.mark.parametrize(
    "module,builder", [("layer", "kda_layer"), ("dsa_post", "dsa_post")]
)
def test_snapshot_executes_the_edit(tmp_path, monkeypatch, module, builder):
    from sgl_amd_mono.kimi_k31 import gfx950

    base = _builder("base")
    monkeypatch.setattr(
        gfx950,
        module,
        SimpleNamespace(SOURCES="live", **{builder: base}),
        raising=False,
    )
    path = tmp_path / f"{module}.py"
    path.write_text(f"SOURCES = kernel_sources(__name__)\n{builder} = edited\n")
    first = snapshot(path, "kimi_k31")
    path.write_text(path.read_text() + "# another build\n")
    second = snapshot(path, "kimi_k31")
    ns = {"edited": _builder("new")}
    exec(first, ns)
    key = ns["SOURCES"]
    assert key.startswith("live-")
    call = ns["make_forward"](lambda: select_builder(base)(48, opt=1)[0])
    assert call() == ("new", 48, 1)
    exec(second, ns)
    assert key != ns["SOURCES"]
    assert select_builder(base) is base


def test_refuse_unknown_source(tmp_path):
    with pytest.raises(ValueError, match="expected one of"):
        snapshot(tmp_path / "other.py", "kimi_k31")
    path = tmp_path / "layer.py"
    path.write_text("SOURCES = 'old'\n")
    with pytest.raises(ValueError, match="SOURCES"):
        snapshot(path, "kimi_k31")


@pytest.mark.parametrize("change", [False, True])
def test_muse_layout_and_cross_model_isolation(tmp_path, monkeypatch, change):
    from sgl_amd_mono import muse_spark

    def installed():
        return "stock", {"mids": 0, "ys": 32, "yout": 64, "bytes": 80}

    def edited():
        _, offsets = installed()
        if change:
            offsets["yout"] += 4
        return "edit", offsets

    monkeypatch.setattr(
        muse_spark,
        "tpx_fp8x",
        SimpleNamespace(SOURCES="muse", build_fused=installed),
        raising=False,
    )
    path = tmp_path / "tpx_fp8x.py"
    path.write_text("SOURCES = kernel_sources(__name__)\nbuild_fused = edited\n")
    ns = {"edited": edited}
    exec(snapshot(path, "muse_spark"), ns)
    assert ns["SOURCES"].startswith("muse-")
    kimi = _builder("kda")

    def forward():
        assert select_builder(kimi) is kimi
        return select_builder(installed)()[0]

    candidate = ns["make_forward"](forward)
    if change:
        with pytest.raises(ValueError, match="layout"):
            candidate()
    else:
        assert candidate() == "edit"
    assert forward() == "stock"
    with pytest.raises(ValueError, match="expected one of"):
        snapshot(path, "kimi_k31")
