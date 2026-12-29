# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the automatic AST import & class-scoped contract verifier."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_contract


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class TestContractVerifier(unittest.TestCase):
    def test_auto_verifies_imports_without_sglang_reads_and_ignores_locals(self):
        with tempfile.TemporaryDirectory() as tmp:
            sgl = Path(tmp) / "sglang"
            _write(
                sgl,
                "srt/mod.py",
                "EXPORTED = 1\n"
                "def helper():\n"
                "    local_only = 2\n"
                "    return local_only\n",
            )
            _write(sgl, "srt/sub/__init__.py", "")
            _write(sgl, "srt/sub/leaf.py", "def f(): pass\n")

            plugin = _write(
                Path(tmp),
                "plugin.py",
                "from sglang.srt.mod import EXPORTED, helper, local_only, missing\n"
                "from sglang.srt.sub import leaf\n"
                "import sglang.srt.ghost\n",
            )
            errors = test_contract.check_sglang_imports(plugin, root=sgl)
            joined = "\n".join(errors)
            self.assertEqual(len(errors), 3)
            self.assertNotIn("EXPORTED", joined)
            self.assertNotIn("helper", joined)
            self.assertNotIn("leaf", joined)
            self.assertIn("local_only", joined)
            self.assertIn("missing", joined)
            self.assertIn("sglang.srt.ghost", joined)

    def test_handles_version_fallback_try_except_and_lazy_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            sgl = Path(tmp) / "sglang"
            _write(
                sgl,
                "old/spec.py",
                '_LAZY_EXPORTS = {"Spec": (".impl", "Spec")}\n'
                "def __getattr__(name): ...\n",
            )
            plugin_ok = _write(
                Path(tmp),
                "ok.py",
                "try:\n"
                "    from sglang.new.spec import Spec\n"
                "except ModuleNotFoundError:\n"
                "    from sglang.old.spec import Spec\n",
            )
            self.assertEqual(
                test_contract.check_sglang_imports(plugin_ok, root=sgl), []
            )

            plugin_bad = _write(
                Path(tmp),
                "bad.py",
                "try:\n"
                "    from sglang.new.spec import Ghost\n"
                "except ModuleNotFoundError:\n"
                "    from sglang.old.spec import Ghost\n",
            )
            errors = test_contract.check_sglang_imports(plugin_bad, root=sgl)
            self.assertEqual(len(errors), 1)
            self.assertIn("all import branches failed", errors[0])

    def test_class_scoped_attribute_pin_catches_wrong_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            sgl = Path(tmp) / "sglang"
            _write(
                sgl,
                "srt/logits.py",
                "class Other:\n"
                "    vocab_size: int = 10\n"
                "class LogitsProcessor:\n"
                "    def __init__(self):\n"
                "        self.temperature = 1.0\n",
            )
            plugin = _write(
                Path(tmp),
                "reads.py",
                'SGLANG_READS = {"srt/logits.py": ("LogitsProcessor.temperature", "LogitsProcessor.vocab_size")}\n',
            )
            missing = test_contract.check_declared_reads(plugin, root=sgl)
            self.assertEqual(missing, ["srt/logits.py: LogitsProcessor.vocab_size"])


if __name__ == "__main__":
    unittest.main()
