# SPDX-License-Identifier: Apache-2.0
"""Shared fast-PR gating and logged-server lifecycle helpers for ``test/e2e``."""

import contextlib
import os
import tempfile
import unittest
from pathlib import Path

from sglang.test.test_utils import terminate_and_kill_process_tree

PR_FAST = os.environ.get("MONO_CI_PR_FAST") == "1"
SKIP_PR_FAST = unittest.skipIf(
    PR_FAST, "full suite runs on nightly/weekly or with run-ci-full"
)


def read_log_since(path: str, offset: int = 0) -> str:
    """Read a server log file from byte ``offset`` without sharing file cursors."""
    return Path(path).read_bytes()[offset:].decode("utf-8", errors="replace")


class LoggedServerMixin:
    """Manage a class-scoped SGLang server process with UTF-8 stdout/stderr logs."""

    process = None
    _log_stack = None

    @classmethod
    def _launch_logged_server(cls, launcher):
        stack = contextlib.ExitStack()
        try:
            cls.out = stack.enter_context(
                tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".out")
            )
            cls.err = stack.enter_context(
                tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".err")
            )
            cls.process = launcher((cls.out, cls.err))
        except BaseException:
            stack.close()
            raise
        cls._log_stack = stack

    @classmethod
    def tearDownClass(cls):
        try:
            if cls.process is not None:
                terminate_and_kill_process_tree(cls.process)
                cls.process = None
        finally:
            if cls._log_stack is not None:
                cls._log_stack.close()
                cls._log_stack = None
