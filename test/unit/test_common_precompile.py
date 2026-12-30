# SPDX-License-Identifier: Apache-2.0
"""Unit tests for sgl_amd_mono.common.precompile (native FlyDSL >= 0.6.0 compile_only & run_compiled)."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

import sgl_amd_mono.common.precompile as precompile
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


class _FakeCompileEnv:
    @property
    def compile_only(self) -> bool:
        return os.environ.get("COMPILE_ONLY", "").lower() in ("1", "true", "yes", "on")


class TestCommonPrecompile(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_modules = {
            name: sys.modules.get(name)
            for name in (
                "flydsl",
                "flydsl.compiler",
                "flydsl.expr",
                "flydsl.expr.typing",
                "flydsl.utils",
                "flydsl.utils.env",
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
            self.compiled_calls.append((target, args, kwargs))

            def _compiled(*run_args):
                self.runs.append((target, run_args))
                return run_args

            return _compiled

        flydsl = types.ModuleType("flydsl")
        compiler = types.ModuleType("flydsl.compiler")
        expr = types.ModuleType("flydsl.expr")
        typing_mod = types.ModuleType("flydsl.expr.typing")
        utils_mod = types.ModuleType("flydsl.utils")
        env_mod = types.ModuleType("flydsl.utils.env")
        compiler.compile = fake_compile  # type: ignore[attr-defined]
        typing_mod.Stream = _Stream  # type: ignore[attr-defined]
        env_mod.compile = _FakeCompileEnv()  # type: ignore[attr-defined]
        utils_mod.env = env_mod  # type: ignore[attr-defined]
        flydsl.compiler = compiler  # type: ignore[attr-defined]
        flydsl.expr = expr  # type: ignore[attr-defined]
        flydsl.utils = utils_mod  # type: ignore[attr-defined]
        expr.typing = typing_mod  # type: ignore[attr-defined]
        sys.modules["flydsl"] = flydsl
        sys.modules["flydsl.compiler"] = compiler
        sys.modules["flydsl.expr"] = expr
        sys.modules["flydsl.expr.typing"] = typing_mod
        sys.modules["flydsl.utils"] = utils_mod
        sys.modules["flydsl.utils.env"] = env_mod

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
        """Native compile_only=True must not mutate COMPILE_ONLY and must be reused on first run."""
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

        self.assertEqual(run_compiled(launcher, 11, 22, "s1"), (11, 22, "s1"))
        self.assertEqual(len(self.compiled_calls), 1)
        self.assertEqual(self.runs, [(launcher, (11, 22, "s1"))])
        self.assertEqual(compiled(33, 44, "s2"), (33, 44, "s2"))

    def test_compile_only_handles_streamless_launcher_and_wrapper(self):
        """Wrapper objects and launchers without a stream param must still precompile and reuse."""
        launcher = _FakeLauncher(lambda x: None)
        wrapper = _FakeWrapper(launcher)
        compile_only(wrapper)
        self.assertEqual(self.compiled_calls, [(launcher, (0,), {})])
        run_compiled(wrapper, 99)
        self.assertEqual(len(self.compiled_calls), 1)
        self.assertEqual(self.runs, [(launcher, (99,))])

    def test_run_compiled_cold_compiles_once_then_reuses(self):
        """Cold run_compiled must compile once and reuse the CompiledFunction on subsequent calls."""
        launcher = _FakeLauncher(lambda x, stream=None: None)
        run_compiled(launcher, 7, "s1")
        run_compiled(launcher, 8, "s2")
        self.assertEqual(self.compiled_calls, [(launcher, (7, "s1"), {})])
        self.assertEqual(self.runs, [(launcher, (7, "s1")), (launcher, (8, "s2"))])

    def test_run_compiled_honors_compile_only_env_for_cold_precompiled_and_warm(self):
        """COMPILE_ONLY=1 must never execute a cold, precompiled, or previously warmed launcher."""
        cold = _FakeLauncher(lambda x, stream=None: None)
        precompiled = _FakeLauncher(lambda x, stream=None: None)
        warm = _FakeLauncher(lambda x, stream=None: None)

        compile_only(precompiled)
        self.assertEqual(run_compiled(warm, 1, "s0"), (1, "s0"))
        self.assertEqual(self.runs, [(warm, (1, "s0"))])

        os.environ["COMPILE_ONLY"] = "1"
        self.assertIsNone(run_compiled(cold, 2, "s1"))
        self.assertIsNone(run_compiled(precompiled, 3, "s2"))
        self.assertIsNone(run_compiled(warm, 4, "s3"))
        # Cold launcher compiled, none of the three launched under COMPILE_ONLY=1.
        self.assertEqual(
            [t for t, _, _ in self.compiled_calls], [precompiled, warm, cold]
        )
        self.assertEqual(self.runs, [(warm, (1, "s0"))])

        # Clearing COMPILE_ONLY resumes normal execution without recompiling.
        os.environ.pop("COMPILE_ONLY")
        self.assertEqual(run_compiled(cold, 5, "s4"), (5, "s4"))
        self.assertEqual(len(self.compiled_calls), 3)
        self.assertEqual(self.runs[-1], (cold, (5, "s4")))

    def test_cross_gpu_reuse_raises_clear_error(self):
        """Reusing one launcher's cached CompiledFunction on another GPU must fail loudly (FlyDSL #1536)."""
        launcher = _FakeLauncher(lambda x, stream=None: None)
        with mock.patch.object(precompile, "_current_device", return_value=0):
            compile_only(launcher)
            self.assertEqual(run_compiled(launcher, 1, "s0"), (1, "s0"))
        with (
            mock.patch.object(precompile, "_current_device", return_value=1),
            self.assertRaisesRegex(RuntimeError, r"cuda:0.*cuda:1.*FlyDSL#1536"),
        ):
            run_compiled(launcher, 2, "s1")

    def test_old_flydsl_without_compile_only_kwarg_fails_clearly(self):
        """FlyDSL < 0.5.2 lacking compile_only=True must raise an actionable RuntimeError."""

        def legacy_compile(target, *args, **kwargs):
            return lambda *a: a

        sys.modules["flydsl.compiler"].compile = legacy_compile  # type: ignore[attr-defined]
        launcher = _FakeLauncher(lambda x: None)
        with self.assertRaisesRegex(RuntimeError, r"FlyDSL >= 0\.6\.0"):
            compile_only(launcher)


if __name__ == "__main__":
    unittest.main()
