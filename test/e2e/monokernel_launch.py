# SPDX-License-Identifier: Apache-2.0
"""Launch a recipe's server with the monokernels on, as each serving test does."""

import os

from sglang.kernels.plugin_kernels.amd.spec import FLAG
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, popen_launch_server

# Kimi-K3.1 loads ~1.56 TB from disk; a cold FlyDSL cache compiles each batch size.
LAUNCH_TIMEOUT = 3600


def launch(model, args, env, *, extra_env=None, extra_args=(), log=None):
    """Serve ``model`` with the recipe's ``args`` and ``env``, the monokernel flag, and a
    test's ``extra_args`` and ``extra_env`` on top."""
    return popen_launch_server(
        model,
        DEFAULT_URL_FOR_TEST,
        timeout=LAUNCH_TIMEOUT,
        other_args=[*args, FLAG, *extra_args],
        env={**os.environ, **env, **(extra_env or {})},
        return_stdout_stderr=log,
    )
