# SPDX-License-Identifier: Apache-2.0
"""Closed-form oracle for a constant-magnitude row sent by all four ranks."""


def check_row(outputs, rank, sign):
    codes, scales, residual = outputs
    # Powers of two survive the INT8 round trip after BF16 rounding. Each
    # sender contributes 2**(sender + rank). Only the owner adds rank+1.
    expected = sign * 15 * (2**rank) + (rank + 1) + 2
    assert (residual == expected).all()
    # A constant row normalizes to +/-1. E8M0 stores 2**-8 with bias 127.
    assert (scales == 119).all()
    assert (codes.float() == sign * 256).all()
