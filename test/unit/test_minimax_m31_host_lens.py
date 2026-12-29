# SPDX-License-Identifier: Apache-2.0
"""``SGLANG_AMD_MONO_M31_GPU_LENS`` on SGLang's ROCm MiniMax backend, in both states."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.minimax_m31 import host_lens

rocm = pytest.importorskip("sglang.srt.layers.attention.minimax_sparse.rocm_backend")
from sglang.srt.layers.attention.minimax_sparse.hybrid_backend import (  # noqa: E402
    MiniMaxHybridAttnBackend as Hybrid,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

Sparse = rocm.MiniMaxROCmSparseAttnBackend
DRAFTS, ROW_WIDTH = 8, 4096 + 8


@pytest.fixture
def install(monkeypatch):
    """``install(value)`` with the switch at ``value``; the classes are put back after."""
    original = Sparse.init_forward_metadata_out_graph
    monkeypatch.setattr(Sparse, "init_forward_metadata_out_graph", original)
    monkeypatch.setattr(Sparse, "_m31_gpu_lens", False, raising=False)
    for cls in (Sparse, Hybrid):
        monkeypatch.setattr(cls, "needs_cpu_seq_lens", True)

    def run(value):
        monkeypatch.setenv(host_lens.ENV, value)
        host_lens.install()

    return run


def _bound(seq_lens_cpu):
    """The KV bound of an eager verify step of one request with a 100-token prefix."""
    backend = Sparse.__new__(Sparse)
    backend._linear_verify, backend._msa_owns_decode = True, False
    backend.index_cache_enabled = False
    backend.speculative_num_draft_tokens, backend.max_kv_len = DRAFTS, ROW_WIDTH
    backend.init_forward_metadata_out_graph(
        SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([100], dtype=torch.int32),
            seq_lens_cpu=seq_lens_cpu,
        )
    )
    return backend._max_seqlen_k


def test_on_a_step_without_host_lengths_takes_the_capture_bound(install):
    install("1")
    assert not Sparse.needs_cpu_seq_lens and not Hybrid.needs_cpu_seq_lens
    assert _bound(None) == ROW_WIDTH
    # a step that has the host's lengths keeps SGLang's bound
    assert _bound(torch.tensor([100])) == 100 + DRAFTS


def test_off_sglangs_backend_is_untouched(install):
    original = Sparse.init_forward_metadata_out_graph
    install("0")
    assert Sparse.init_forward_metadata_out_graph is original
    assert Sparse.needs_cpu_seq_lens and Hybrid.needs_cpu_seq_lens
    assert _bound(torch.tensor([100])) == 100 + DRAFTS
