"""Regression tests for the stdlib YAML fallback (no PyYAML installed).

The fallback parser is what a plain `pip install smerkil` user gets — PyYAML is
not a dependency. It must read the shapes the tool itself writes: `>` folded
system prompts, `- ` hook sequences and confirm policies.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from smerkil.config import _mini_yaml


class MiniYamlTest(unittest.TestCase):
    def test_folded_block_scalar(self):
        data = _mini_yaml(
            "system: >\n"
            "  You are bob, a senior engineer.\n"
            "  Prefer small steps.\n"
            "model: gpt-4o-mini\n"
        )
        self.assertIn("senior engineer. Prefer small steps.", data["system"])
        self.assertEqual(data["model"], "gpt-4o-mini")

    def test_literal_block_scalar(self):
        data = _mini_yaml("desc: |\n  line one\n  line two\n")
        self.assertEqual(data["desc"], "line one\nline two\n")

    def test_strip_chomping(self):
        data = _mini_yaml("system: >-\n  one line\n")
        self.assertEqual(data["system"], "one line")

    def test_sequence_of_mappings(self):
        data = _mini_yaml(
            "hooks:\n"
            "  - event: run_end\n"
            "    command: echo done-hook\n"
            "  - event: tool_before\n"
            "    command: \"echo 'BLOCK: no rm'\"\n"
        )
        hooks = data["hooks"]
        self.assertEqual(len(hooks), 2)
        self.assertEqual(hooks[0]["event"], "run_end")
        self.assertEqual(hooks[1]["command"], "echo 'BLOCK: no rm'")

    def test_confirm_policy_shape(self):
        data = _mini_yaml(
            "confirm:\n"
            "  tools:\n"
            "    - run_shell\n"
            "    - git_commit\n"
            "  patterns:\n"
            "    - tool: run_shell\n"
            "      match: \"rm -rf|sudo\"\n"
            "  ask_once_per_run: true\n"
        )
        cfg = data["confirm"]
        self.assertEqual(cfg["tools"], ["run_shell", "git_commit"])
        self.assertEqual(cfg["patterns"], [{"tool": "run_shell", "match": "rm -rf|sudo"}])
        self.assertTrue(cfg["ask_once_per_run"])

    def test_inline_list_and_numbers(self):
        data = _mini_yaml(
            "tools: [read_file, run_shell]\n"
            "budget:\n"
            "  tokens: 50000\n"
            "  usd: 0.5\n"
        )
        self.assertEqual(data["tools"], ["read_file", "run_shell"])
        self.assertEqual(data["budget"]["tokens"], 50000)
        self.assertAlmostEqual(data["budget"]["usd"], 0.5)

    def test_hash_inside_quotes_is_kept(self):
        data = _mini_yaml('pattern: "a # not a comment"\nother: 1  # comment\n')
        self.assertEqual(data["pattern"], "a # not a comment")
        self.assertEqual(data["other"], 1)

    def test_comments_and_blank_lines_ignored(self):
        data = _mini_yaml("# leading comment\n\nname: bob\n\n# trailing\n")
        self.assertEqual(data, {"name": "bob"})

    def test_scaffold_template_roundtrip(self):
        import smerkil.cli as cli

        with tempfile.TemporaryDirectory() as td:
            old = cli._agent_dir
            cli._agent_dir = lambda name: Path(td) / "agents" / name
            try:
                args = MagicMock()
                args.name = "bob"
                args.role = "coder"
                self.assertEqual(cli.cmd_new(args), 0)
                text = (Path(td) / "agents" / "bob" / "agent.yaml").read_text(encoding="utf-8")
            finally:
                cli._agent_dir = old
        data = _mini_yaml(text)
        self.assertIn("senior software engineer", data["system"])
        self.assertEqual(data["name"], "bob")
        self.assertIn("run_shell", data["tools"])


if __name__ == "__main__":
    unittest.main()