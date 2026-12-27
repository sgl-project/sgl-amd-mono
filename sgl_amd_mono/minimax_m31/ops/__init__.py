# SPDX-License-Identifier: Apache-2.0
"""Standalone MiniMax-M3.1-Flash operators, one package per family.

A family's modules hold the ``prepare_<op>`` functions and choose a kernel for each call;
its ``kernels/`` holds the device code. ``OPERATORS`` in ``sgl_amd_mono/__init__.py`` lists
what SGLang can ask for.
"""
