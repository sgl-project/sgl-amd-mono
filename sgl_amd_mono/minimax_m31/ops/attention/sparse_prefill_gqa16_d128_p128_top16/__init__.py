# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Single-KV-head NVFP4 sparse prefill on gfx950."""

from .host import nvfp4_sparse_prefill

__all__ = ["nvfp4_sparse_prefill"]
