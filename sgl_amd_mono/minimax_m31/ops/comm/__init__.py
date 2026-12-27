# SPDX-License-Identifier: Apache-2.0
"""Select peer operations before loading their device and IPC code."""

from importlib import import_module


def for_world_size(world_size: int):
    """Reject unsupported peer counts before loading or opening IPC resources."""
    if world_size != 4:
        raise ImportError(f"MiniMax M3.1 has no collectives for {world_size} ranks")
    # Not an import statement: ``kernel_sources`` follows those, and every kernel that
    # imports this package would then be keyed on all the collectives.
    return import_module(".api", __name__)
