# SPDX-License-Identifier: Apache-2.0
"""Unit tests for normalized-AST forward-drift hashing (test/unit/ast_drift.py)."""

from __future__ import annotations

import unittest

import ast_drift


class TestNormalizedAstDrift(unittest.TestCase):
    def test_ignores_comments_docstrings_and_formatting(self):
        base = (
            "class M:\n"
            "    def forward(self, x, y=1):\n"
            '        """Original docstring."""\n'
            "        # original comment\n"
            "        return x + y\n"
        )
        reformatted = (
            "class M:\n"
            "    def forward(\n"
            "        self,\n"
            "        x,\n"
            "        y=1,\n"
            "    ):\n"
            '        """Updated docstring with more words."""\n'
            "\n"
            "        # completely different comment\n"
            "        return (x + y)\n"
        )
        self.assertEqual(
            ast_drift.definitions_from_source(base)["M.forward"],
            ast_drift.definitions_from_source(reformatted)["M.forward"],
        )

    def test_detects_real_code_changes(self):
        base = "class M:\n    def forward(self, x, y=1):\n        return x + y\n"
        changed_op = "class M:\n    def forward(self, x, y=1):\n        return x - y\n"
        changed_default = (
            "class M:\n    def forward(self, x, y=2):\n        return x + y\n"
        )
        changed_branch = (
            "class M:\n"
            "    def forward(self, x, y=1):\n"
            "        if x:\n"
            "            return x + y\n"
            "        return y\n"
        )
        h_base = ast_drift.definitions_from_source(base)["M.forward"]
        self.assertNotEqual(
            h_base, ast_drift.definitions_from_source(changed_op)["M.forward"]
        )
        self.assertNotEqual(
            h_base, ast_drift.definitions_from_source(changed_default)["M.forward"]
        )
        self.assertNotEqual(
            h_base, ast_drift.definitions_from_source(changed_branch)["M.forward"]
        )


if __name__ == "__main__":
    unittest.main()
