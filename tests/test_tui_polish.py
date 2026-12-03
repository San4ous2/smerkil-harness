import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from smerkil.config import AgentConfig
from smerkil.tui import ChatSession, _common_prefix
from smerkil.ui import Console, Theme


def session(with_banner=False):
    t = Theme()
    t.width = 100
    t.enabled = False
    t.unicode = False
    stream = io.StringIO()
    cfg = AgentConfig(name="default", model="m", base_url="https://example.test/v1")
    return ChatSession(Console(t, stream=stream), Path(tempfile.mkdtemp()), cfg,
                       show_banner=with_banner), stream


class HealHistory(unittest.TestCase):
    def test_dangling_tool_round_is_dropped(self):
        s, _ = session()
        s.history = [
            {"role": "user", "content": "do it"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "ok"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "2"}]},
        ]
        s._heal_history()
        self.assertEqual([m["role"] for m in s.history], ["user"])

    def test_complete_turn_is_left_alone(self):
        s, _ = session()
        s.history = [{"role": "user", "content": "hi"},
                     {"role": "assistant", "content": "hello"}]
        s._heal_history()
        self.assertEqual(len(s.history), 2)

    def test_empty_history_is_fine(self):
        s, _ = session()
        s._heal_history()
        self.assertEqual(s.history, [])


class CommonPrefix(unittest.TestCase):
    def test_shared_start(self):
        self.assertEqual(_common_prefix(["/model", "/mode"]), "/mode")

    def test_nothing_shared(self):
        self.assertEqual(_common_prefix(["/a", "/b"]), "/")

    def test_empty(self):
        self.assertEqual(_common_prefix([]), "")


class Completion(unittest.TestCase):
    def setUp(self):
        self.s, _ = session()
        self.dir = tempfile.mkdtemp()
        Path(self.dir, "readme.md").write_text("x")
        Path(self.dir, "report.txt").write_text("x")
        Path(self.dir, "src").mkdir()
        self.cwd = mock.patch("os.getcwd", return_value=self.dir)
        self.cwd.start()
        self.chdir = mock.patch.object(Path, "cwd", return_value=Path(self.dir))
        self.chdir.start()

    def tearDown(self):
        self.chdir.stop()
        self.cwd.stop()

    def test_single_command_completes_with_a_space(self):
        self.assertEqual(self.s._complete("/he"), "/help ")

    def test_ambiguous_command_extends_to_the_common_prefix(self):
        self.assertEqual(self.s._complete("/mo"), "/model ")

    def test_unknown_command_gives_nothing(self):
        self.assertIsNone(self.s._complete("/zzz"))

    def test_file_name_completes(self):
        self.assertEqual(self.s._complete("read rea"), "read readme.md")

    def test_directory_gets_a_slash(self):
        proposal = self.s._complete("look sr")
        self.assertIsNotNone(proposal)
        self.assertTrue(str(proposal).endswith("src/"))

    def test_other_prefix_finds_the_only_match(self):
        self.assertEqual(self.s._complete("rep"), "report.txt")

    def test_ambiguous_files_extend_only_when_it_helps(self):
        self.assertIsNone(self.s._complete("re"))

    def test_plain_word_with_no_match_is_untouched(self):
        self.assertIsNone(self.s._complete("nothing here"))


class SubmitSurvivesInterrupt(unittest.TestCase):
    def test_ctrl_c_keeps_the_session_alive(self):
        s, stream = session()
        agent = mock.Mock()
        agent.run.side_effect = KeyboardInterrupt
        s.agent = agent
        s.history = [{"role": "user", "content": "x"},
                     {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}]
        s.submit("x")  # must not raise
        out = stream.getvalue()
        self.assertIn("interrupted", out)
        self.assertEqual([m["role"] for m in s.history], ["user"])
