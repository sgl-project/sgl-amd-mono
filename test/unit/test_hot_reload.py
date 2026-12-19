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


def test_wide_votes_after_compile_before_launch(monkeypatch):
    from sgl_amd_mono.kimi_k31 import wide

    runner = object.__new__(wide.Wide)
    runner.rank, runner.group, runner._reload_plans = 0, object(), {}
    monkeypatch.setattr(wide.torch.cuda, "is_current_stream_capturing", lambda: False)
    base = _builder("base")
    launched = []

    def run():
        build = runner._reload_builder(base, (12, 3, False, None))
        launched.append(build(12, opt=0)[0])

    candidate = candidate_forward(run, base, _builder("edit"), layout=layout)
    compiled = []
    monkeypatch.setattr(wide, "compile_only", compiled.append)
    monkeypatch.setattr(
        wide, "_gather_rank_sets", lambda group, errors: [(1, "compile")]
    )
    with pytest.raises(RuntimeError, match="compile"):
        candidate()
    assert not launched and not runner._reload_plans

    monkeypatch.setattr(wide, "_gather_rank_sets", lambda group, errors: [])
    candidate()
    monkeypatch.setattr(wide.torch.cuda, "is_current_stream_capturing", lambda: True)
    candidate()
    assert launched == [("edit", 12, 0)] * 2
    assert compiled == launched  # Retry after rejection, reuse on capture.


def test_wide_restores_buckets_only_at_forward_boundaries(monkeypatch):
    import torch

    from sgl_amd_mono.kimi_k31.gfx950 import stages
    from sgl_amd_mono.kimi_k31.wide import Wide

    def sort_init(buf, rows, kind):
        assert kind == "aux16"
        buf.fill_(rows)

    monkeypatch.setattr(
        stages, "moe_front", SimpleNamespace(sort_init=sort_init), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    wide = object.__new__(Wide)
    wide.tabs = {"old": 1}
    pool = torch.full((8,), float("nan"))
    private = torch.full((4,), float("nan"))
    wide.bufs = {
        8: dict(
            acc_o=pool,
            acc_u=pool.clone(),
            ip_buf=pool.clone(),
            scratch=torch.ones(8),
            cnt=torch.ones(2),
            sort=torch.ones(4),
            sortv={"kind": "aux16"},
        ),
        4: dict(acc_o=private, scratch_dsa=torch.ones(4), cnt_dsa=None, sortv=None),
    }

    def run():
        return wide._ensure(b=8, L=4)

    def check_clean(bufs):
        assert bufs["acc_o"] is pool and wide.bufs[4]["acc_o"] is private
        for key in ("ip_buf", "acc_u", "acc_o", "scratch", "cnt"):
            assert not bufs[key].any()
        assert not private.any() and not wide.bufs[4]["scratch_dsa"].any()
        assert (bufs["sort"] == 8).all() and not wide.tabs

    base = _builder("kda")
    swap = candidate_forward(run, base, _builder("edit"), layout=layout)
    assert run()["acc_o"].isnan().all()
    check_clean(swap())
    pool.fill_(7)
    private.fill_(float("nan"))
    wide.tabs["rebuilt"] = 1
    assert (swap()["acc_o"] == 7).all() and wide.tabs
    check_clean(run())

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="warm up"):
        swap()
    assert run()["acc_o"] is pool
