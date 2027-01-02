# SPDX-License-Identifier: Apache-2.0
"""What a test, the kernel harness or a compile-only build sets in place of the serving
process's own values, before it imports the kernels (they read these once, at import) or
builds the ``StepRunner`` (the layer stamps). Serving sets none of them."""

from __future__ import annotations

TP: int | None = None  # else SGLang's TP group (``kernels/dims.py``)
PAGE_SIZE: int | None = None  # else SGLang's KV page size
IOD: int | None = (
    None  # the die-local expert weights' mode (width plan ``iod``), else on
)
SERVE_MAX_ROWS: int | None = None  # the rows the buffers are laid out for, else 96

# A layer-stamps build (``runner.py``): the record files' prefix, the steps between two
# records, whether a record carries the routed expert ids, and 8 more points a layer
# inside the index chain.
LAYER_STAMPS: str | None = None
LAYER_STAMPS_EVERY = 256
LAYER_STAMPS_IDS = False
LAYER_STAMPS_INDEX = False
