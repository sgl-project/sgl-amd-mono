# SPDX-License-Identifier: Apache-2.0
"""Standalone MiniMax-M3.1-Flash operators, one package per family.

A family's ``__init__`` lists the ``prepare_<op>`` functions SGLang may call. The modules
beside it choose a kernel, and ``kernels/`` holds the device code.
"""
