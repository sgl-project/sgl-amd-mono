# SPDX-License-Identifier: Apache-2.0
"""Unit tests for sgl_amd_mono.common.precompile (native FlyDSL 0.6 compile_only & run_compiled)."""

from __future__ import annotations

import os
import sys
import types
import unittest

from sgl_amd_mono.common.precompile import compile_only, run_compiled


class _FakeLauncher:
    def __init__(self, func):
        self.func = func

    def __call__(self, *args, **kwargs):
        raise AssertionError("plain launcher should not be called directly")


class _FakeWrapper:
    def __init__(self, launch):
        self.launch = launch
        self.func = launch.func


class TestCommonPrecompile(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_modules = {
            name: sys.modules.get(name)
            for name in (
                "flydsl",
                "flydsl.compiler",
                "flydsl.expr",
                "flydsl.expr.typing",
            )
        }
        self._saved_compile_only = os.environ.pop("COMPILE_ONLY", None)
        self.compiled_calls: list[tuple] = []
        self.runs: list[tuple] = []

        class _Stream:
            def __init__(self, value=None):
                self.value = value

        self.Stream = _Stream

        def fake_compile(target, *args, compile_only=False, **kwargs):
            self.assertTrue(compile_only)
            self.assertNotIn("COMPILE_ONLY", os.environ)
            self.compiled_calls.append((target, args, kwargs))

            def _compiled(*run_args):
                self.runs.append((target, run_args))
                return run_args

            return _compiled

        flydsl = types.ModuleType("flydsl")
        compiler = types.ModuleType("flydsl.compiler")
        expr = types.ModuleType("flydsl.expr")
        typing_mod = types.ModuleType("flydsl.expr.typing")
        compiler.compile = fake_compile  # type: ignore[attr-defined]
        typing_mod.Stream = _Stream  # type: ignore[attr-defined]
        flydsl.compiler = compiler  # type: ignore[attr-defined]
        flydsl.expr = expr  # type: ignore[attr-defined]
        expr.typing = typing_mod  # type: ignore[attr-defined]
        sys.modules["flydsl"] = flydsl
        sys.modules["flydsl.compiler"] = compiler
        sys.modules["flydsl.expr"] = expr
        sys.modules["flydsl.expr.typing"] = typing_mod

    def tearDown(self) -> None:
        for name, mod in self._saved_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        if self._saved_compile_only is not None:
            os.environ["COMPILE_ONLY"] = self._saved_compile_only
        else:
            os.environ.pop("COMPILE_ONLY", None)

    def test_compile_only_uses_native_keyword_without_env_mutation_and_caches(self):
        launcher = _FakeLauncher(lambda x, y, stream=None: None)
        compiled = compile_only(launcher)
        self.assertNotIn("COMPILE_ONLY", os.environ)
        self.assertEqual(len(self.compiled_calls), 1)
        target, args, kwargs = self.compiled_calls[0]
        self.assertIs(target, launcher)
        self.assertEqual(args, (0, 0))
        self.assertIsInstance(kwargs["stream"], self.Stream)
        self.assertIsNone(kwargs["stream"].value)
        self.assertEqual(self.runs, [])

        # First real run reuses the cached CompiledFunction without recompiling.
        self.assertEqual(run_compiled(launcher, 11, 22, "s1"), (11, 22, "s1"))
        self.assertEqual(len(self.compiled_calls), 1)
        self.assertEqual(self.runs, [(launcher, (11, 22, "s1"))])
        self.assertEqual(compiled(33, 44, "s2"), (33, 44, "s2"))

    def test_compile_only_handles_streamless_launcher_and_wrapper(self):
        launcher = _FakeLauncher(lambda x: None)
        wrapper = _FakeWrapper(launcher)
        compile_only(wrapper)
        self.assertEqual(self.compiled_calls, [(launcher, (0,), {})])
        run_compiled(wrapper, 99)
        self.assertEqual(len(self.compiled_calls), 1)
        self.assertEqual(self.runs, [(launcher, (99,))])

    def test_run_compiled_cold_compiles_once_then_reuses(self):
        launcher = _FakeLauncher(lambda x, stream=None: None)
        run_compiled(launcher, 7, "s1")
        run_compiled(launcher, 8, "s2")
        self.assertEqual(self.compiled_calls, [(launcher, (7, "s1"), {})])
        self.assertEqual(self.runs, [(launcher, (7, "s1")), (launcher, (8, "s2"))])


if __name__ == "__main__":
    unittest.main()
