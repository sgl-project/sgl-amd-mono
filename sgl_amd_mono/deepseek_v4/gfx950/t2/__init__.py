# SPDX-License-Identifier: Apache-2.0
"""The t2 template: two requests a step (14 verify rows, the draft's 12). Isolated from ``t1/`` (one request):
nothing here imports ``t1/`` and ``t1/`` imports nothing here; both use the stage functions of ``stages/`` and
``common/``, so tuning one request count never moves another's machine code.

- ``layer_host.py``: the glue's span hosts -- ``pre`` assembled from this template's groups by its own copy of the
  span assembler, ``post`` one launch written by hand (``post_launch.py``);
- ``draft_host.py``: the DSpark draft's host and its launches at two requests.
"""
