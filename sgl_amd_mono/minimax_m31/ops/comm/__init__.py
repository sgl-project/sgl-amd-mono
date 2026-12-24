# SPDX-License-Identifier: Apache-2.0


def for_world_size(world_size: int):
    """Reject unsupported peer counts before loading or opening IPC resources."""
    if world_size != 4:
        raise ImportError(f"MiniMax M3.1 has no collectives for {world_size} ranks")
    from . import api

    return api
