# SPDX-License-Identifier: Apache-2.0
"""The kernel's sources digest, for each layer kind's copy of the kernel package.

``runtime/variants.py`` loads ``mono/`` once per layer kind under its own package name
(``...gfx950.runtime._kernels_<kind>``), with that kind's ``variant`` module. The
common ``plan.kernel_sources`` finds a module's file from its name, which such a copy's
name does not give, so a copy is digested as the ``mono`` module it was loaded from.
The kind itself goes into the build key (``mono/kernel.py`` ``keyed``)."""

import re

from sgl_amd_mono.common import plan

_COPY = re.compile(r"\.runtime\._kernels_\w+\.")


def kernel_sources(module: str) -> str:
    """``plan.kernel_sources`` of the ``mono`` module that ``module`` is a copy of."""
    return plan.kernel_sources(_COPY.sub(".mono.", module, count=1))
