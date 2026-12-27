# SPDX-License-Identifier: Apache-2.0
"""Decode an MXFP8 sequence-parallel row without using the plugin."""


def unpack_rows(packed):
    import torch

    codes = packed[:, :2048].view(torch.float8_e4m3fn).float().view(-1, 64, 32)
    scales = torch.exp2(packed[:, 2048:].float() - 127)
    return (codes * scales[..., None]).view(-1, 16, 128)
