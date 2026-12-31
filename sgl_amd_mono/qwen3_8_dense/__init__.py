# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-27B dense (Quark MXFP4) decode on gfx950: per layer, K1 runs the
gated-delta-net share and K2 the FFN share (``gfx950/dense_gdn.py``,
``gfx950/dense_ffn.py``); full-attention layers keep SGLang's attention."""
