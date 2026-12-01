"""Tests for the terminal UI, provider/base-URL handling, the credential store
and the `smerkil init` wizard (including the non-interactive path)."""
import io
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smerkil.agent import Agent
from smerkil.config import AgentConfig
from smerkil.providers import (
    detect_provider,
    lookup_api_key,
    mask_key,
    normalize_base_url,
    provider_by_id,
    save_credential,
    update_agent_tools,
    update_agent_yaml,
)
from smerkil.ui import Console, StreamView, Theme, summarize_args, summarize_result


# ---------------- base url / providers ----------------
class TestBaseUrl(unittest.TestCase):
    def test_bare_host_gets_scheme(self):
        self.assertEqual(normalize_base_url("api.openai.com/v1"),
                         "https://api.openai.com/v1")
        self.assertEqual(normalize_base_url("localhost:11434/v1"),
                         "http://localhost:11434/v1")

    def test_chat_completions_suffix_stripped(self):
        self.assertEqual(normalize_base_url("https://x.dev/v1/chat/completions"),
                         "https://x.dev/v1")

    def test_google_url_gets_openai_compat_path(self):
        """The single most common cause of 'my Gemini key does not work'."""
        for raw in ("https://generativelanguage.googleapis.com/v1beta",
                    "https://generativelanguage.googleapis.com",
                    "generativelanguage.googleapis.com/v1beta/",
                    "https://generativelanguage.googleapis.com/v1beta/openai"):
            self.assertEqual(
                normalize_base_url(raw),
                "https://generativelanguage.googleapis.com/v1beta/openai", raw)

    def test_empty_url_falls_back_to_preset(self):
        self.assertEqual(normalize_base_url("", "groq"),
                         "https://api.groq.com/openai/v1")
        self.assertEqual(normalize_base_url("", "custom"), "")

    def test_trailing_slash_removed(self):
        self.assertEqual(normalize_base_url("https://a.b/v1/"), "https://a.b/v1")

    def test_detect_provider(self):
        groq = detect_provider("https://api.groq.com/openai/v1")
        ollama = detect_provider("http://localhost:11434/v1")
        self.assertIsNotNone(groq)
        self.assertIsNotNone(ollama)
        self.assertEqual(groq["id"], "groq")            # type: ignore[index]
        self.assertEqual(ollama["id"], "ollama")        # type: ignore[index]
        self.assertIsNone(detect_provider("https://my-router.example.com/v1"))

    def test_model_ids_are_cleaned(self):
        from smerkil.providers import clean_model_ids
        self.assertEqual(clean_model_ids(["models/gemini-2.5-flash",
                                          "models/gemini-2.5-flash-preview-tts",
                                          "models/text-embedding-004",
                                          "gpt-4o-mini", "gpt-4o-mini"]),
                         ["gemini-2.5-flash", "gpt-4o-mini"])

    def test_model_prefix_stripped_in_config(self):
        cfg = AgentConfig.from_dict({"model": "models/gemini-2.5-pro",
                                     "api_key_env": "GEMINI_API_KEY"}, "a", None)
        self.assertEqual(cfg.model, "gemini-2.5-pro")

    def test_provider_by_id(self):
        google = provider_by_id("google")
        self.assertIsNotNone(google)
        self.assertEqual(google["key_env"], "GEMINI_API_KEY")  # type: ignore[index]
        self.assertIsNone(provider_by_id("nope"))


# ---------------- credential store ----------------
class TestCredentials(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {"SMERKIL_HOME": str(self.home)}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop("GEMINI_API_KEY", None)

    def test_save_and_lookup(self):
        path = save_credential("GEMINI_API_KEY", "AIza-test-123")
        self.assertTrue(path.exists())
        self.assertEqual(lookup_api_key("GEMINI_API_KEY"), "AIza-test-123")
        stat = path.stat()
        self.assertEqual(stat.st_mode & 0o777, 0o600, "credential file must be 0600")

    def test_env_var_wins_over_store(self):
        save_credential("GEMINI_API_KEY", "from-store")
        os.environ["GEMINI_API_KEY"] = "from-env"
        self.assertEqual(lookup_api_key("GEMINI_API_KEY"), "from-env")

    def test_saved_file_is_valid_env_syntax(self):
        save_credential("SMERKIL_API_KEY", "sk-abc")
        save_credential("OTHER_KEY", "zzz")
        text = (self.home / "credentials.env").read_text()
        for line in text.splitlines():
            if line and not line.startswith("#"):
                key, _, value = line.partition("=")
                self.assertTrue(key.strip() and value.strip(), line)

    def test_bad_env_name_rejected(self):
        with self.assertRaises(ValueError):
            save_credential("BAD NAME", "x")
        with self.assertRaises(ValueError):
            save_credential("A=B", "x")

    def test_credential_source_reports_the_store(self):
        from smerkil.providers import _INJECTED, apply_credentials, credential_source
        save_credential("STORE_KEY_1", "v1")
        _INJECTED.discard("STORE_KEY_1")
        os.environ.pop("STORE_KEY_1", None)
        self.assertEqual(credential_source("STORE_KEY_1"), "")
        apply_credentials()
        self.assertEqual(credential_source("STORE_KEY_1"), "credential store")
        os.environ["STORE_KEY_1"] = "from-env"
        _INJECTED.discard("STORE_KEY_1")
        self.assertEqual(credential_source("STORE_KEY_1"), "environment")

    def test_mask_never_reveals_middle(self):
        masked = mask_key("AIzaSyABCDEFGHIJKLMNOP")
        self.assertNotIn("SyABCDEFG", masked)
        self.assertEqual(mask_key(""), "(none)")


# ---------------- config wiring ----------------
class TestConfigProviderWiring(unittest.TestCase):
    def test_key_env_implies_base_url(self):
        cfg = AgentConfig.from_dict({"api_key_env": "GEMINI_API_KEY",
                                     "model": "gemini-2.5-flash"}, "a", None)
        self.assertEqual(cfg.base_url,
                         "https://generativelanguage.googleapis.com/v1beta/openai")

    def test_explicit_base_url_normalized(self):
        cfg = AgentConfig.from_dict({"base_url": "https://generativelanguage.googleapis.com/v1beta",
                                     "api_key_env": "GEMINI_API_KEY"}, "a", None)
        self.assertTrue(cfg.base_url.endswith("/v1beta/openai"))

    def test_unknown_key_env_keeps_openai_default(self):
        cfg = AgentConfig.from_dict({"api_key_env": "SOME_PRIVATE_KEY"}, "a", None)
        self.assertEqual(cfg.base_url, "https://api.openai.com/v1")

    def test_resolve_api_key_reads_credential_store(self):
        with TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"SMERKIL_HOME": tmp}, clear=False):
                os.environ.pop("MY_TEST_KEY", None)
                save_credential("MY_TEST_KEY", "secret-value")
                cfg = AgentConfig.from_dict({"api_key_env": "MY_TEST_KEY"}, "a", None)
                self.assertEqual(cfg.resolve_api_key(), "secret-value")

    def test_resolve_api_key_message_mentions_init(self):
        cfg = AgentConfig.from_dict({"api_key_env": "NOPE_KEY_XYZ"}, "a", None)
        os.environ.pop("NOPE_KEY_XYZ", None)
        with TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"SMERKIL_HOME": tmp}, clear=False):
                with self.assertRaises(RuntimeError) as cm:
                    cfg.resolve_api_key()
        self.assertIn("smerkil init", str(cm.exception))


# ---------------- agent.yaml patching ----------------
class TestAgentYamlPatch(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "agent.yaml"
        self.path.write_text(
            "name: demo\n"
            "model: gpt-4o-mini\n"
            "# base_url: https://api.openai.com/v1   # commented example\n"
            "system: >\n  be nice\n"
            "tools: [read_file, write_file, list_dir]\n",
            encoding="utf-8")

    def test_replaces_commented_key_and_keeps_other_lines(self):
        update_agent_yaml(self.path, {"base_url": "https://x.dev/v1"})
        text = self.path.read_text()
        self.assertIn("base_url: https://x.dev/v1", text)
        self.assertNotIn("# base_url:", text)
        self.assertIn("model: gpt-4o-mini", text)
        self.assertIn("system: >", text)
        self.assertIn("  be nice", text)

    def test_replaces_existing_uncommented_key_only_once(self):
        update_agent_yaml(self.path, {"model": "gemini-2.5-flash"})
        text = self.path.read_text()
        self.assertEqual(text.count("model: gemini-2.5-flash"), 1)
        self.assertNotIn("model: gpt-4o-mini", text)

    def test_new_key_inserted_after_name(self):
        update_agent_yaml(self.path, {"api_key_env": "GEMINI_API_KEY"})
        lines = self.path.read_text().splitlines()
        self.assertEqual(lines[0], "name: demo")
        self.assertEqual(lines[1], "api_key_env: GEMINI_API_KEY")

    def test_tools_replaced_in_place(self):
        update_agent_tools(self.path, ["read_file", "grep"])
        text = self.path.read_text()
        self.assertIn("tools: [read_file, grep]", text)
        self.assertNotIn("write_file", text)


# ---------------- rendering ----------------
class TestThemeAndGlyphs(unittest.TestCase):
    def test_ascii_fallback(self):
        theme = Theme(enabled=False, unicode_ok=False)
        self.assertEqual(theme.glyph("v"), "|")
        self.assertEqual(theme.glyph("check"), "+")

    def test_unicode_glyphs(self):
        theme = Theme(enabled=False, unicode_ok=True)
        self.assertEqual(theme.glyph("v"), "│")

    def test_disabled_theme_emits_no_escapes(self):
        theme = Theme(enabled=False)
        self.assertEqual(theme.bold("x"), "x")
        self.assertEqual(theme.accent("x"), "x")

    def test_enabled_theme_wraps(self):
        theme = Theme(enabled=True)
        self.assertTrue(theme.err("boom").startswith("\033["))
        self.assertTrue(theme.err("boom").endswith("\033[0m"))

    def test_console_box_renders_all_rows(self):
        buf = io.StringIO()
        console = Console(Theme(enabled=False, unicode_ok=False), stream=buf)
        console.box("title", ["row one", "row two"])
        out = buf.getvalue()
        self.assertIn("title", out)
        self.assertIn("row one", out)
        self.assertIn("row two", out)
        self.assertEqual(len(out.strip().splitlines()), 4)  # top + 2 rows + bottom

    def test_banner_contains_metadata(self):
        buf = io.StringIO()
        console = Console(Theme(enabled=False, unicode_ok=False), stream=buf)
        console.banner("9.9.9", model="gemini-2.5-flash",
                       endpoint="https://x.dev/v1", agent="demo", workspace="/tmp/demo")
        out = buf.getvalue()
        for needle in ("9.9.9", "gemini-2.5-flash", "https://x.dev/v1", "/tmp/demo"):
            self.assertIn(needle, out)


class TestStreamView(unittest.TestCase):
    def _view(self, width=60):
        buf = io.StringIO()
        theme = Theme(enabled=False, unicode_ok=False)
        theme.width = width              # Console reads the real terminal width
        console = Console(theme, stream=buf)
        view = StreamView(console)
        return view, buf

    def test_inline_markdown_stripped_when_colour_off(self):
        view, buf = self._view()
        view.feed("**bold** and `code` and a [link](https://x.dev)\n")
        view.flush()
        out = buf.getvalue()
        self.assertNotIn("**", out)
        self.assertNotIn("`", out)
        self.assertIn("bold", out)
        self.assertIn("code", out)
        self.assertIn("link", out)

    def test_bullets_and_headings(self):
        view, buf = self._view()
        view.feed("## Title\n- item one\n- item two\n")
        view.flush()
        out = buf.getvalue()
        self.assertIn("Title", out)
        self.assertIn("item one", out)
        self.assertNotIn("- item", out)

    def test_code_fence_routes_through_code_mode(self):
        view, buf = self._view()
        view.feed("before\n```python\nx = 1\n```\nafter\n")
        view.flush()
        out = buf.getvalue()
        self.assertIn("python", out)
        self.assertIn("x = 1", out)
        self.assertNotIn("```", out)

    def test_long_line_is_wrapped_to_terminal_width(self):
        view, buf = self._view()
        view.feed(("word " * 60) + "\n")
        view.flush()
        for line in buf.getvalue().splitlines():
            self.assertLessEqual(len(line), 62, line)

    def test_streaming_across_chunks_keeps_words_intact(self):
        view, buf = self._view()
        for piece in ("hel", "lo wor", "ld\n"):
            view.feed(piece)
        view.flush()
        self.assertIn("hello world", buf.getvalue())

    def test_no_trailing_output_lost_without_newline(self):
        view, buf = self._view()
        view.feed("partial")
        view.flush()
        self.assertIn("partial", buf.getvalue())


class TestSummaries(unittest.TestCase):
    def test_args_from_json(self):
        out = summarize_args('{"path": "a.py", "mode": "r"}')
        self.assertIn("path=a.py", out)
        self.assertIn("mode=r", out)

    def test_args_bad_json_passthrough(self):
        self.assertEqual(summarize_args("{not json"), "{not json")

    def test_result_error_detected(self):
        self.assertTrue(summarize_result('{"error": "no such file"}').startswith("error:"))

    def test_result_list_and_dict(self):
        self.assertEqual(summarize_result("[1, 2, 3]"), "3 item(s)")
        self.assertIn("a.py", summarize_result('{"path": "a.py", "bytes": 12}'))

    def test_result_plain_text_first_line(self):
        self.assertEqual(summarize_result("line one\nline two"), "line one")


# ---------------- agent events ----------------
def _stub_chat(responses):
    it = iter(responses)

    def chat(payload, on_delta=None, on_tool=None, max_attempts=4, model_chain=None):
        return next(it)
    return chat


class TestAgentEvents(unittest.TestCase):
    def _agent(self, events):
        cfg = AgentConfig(name="demo", model="m", tools=["list_dir"])
        agent = Agent(cfg, self.ws, on_event=lambda kind, payload: events.append((kind, payload)))
        agent.client.chat = _stub_chat([
            {"choices": [{"message": {"role": "assistant", "content": "",
                                      "tool_calls": [{"id": "c1", "type": "function",
                                                      "function": {"name": "list_dir",
                                                                   "arguments": '{"path": "."}'}}]},
                          "finish_reason": "tool_calls"}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "model": "m"},
            {"choices": [{"message": {"role": "assistant", "content": "done"},
                          "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 20, "completion_tokens": 3}, "model": "m"},
        ])
        return agent

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ws = Path(self.tmp.name)
        env = patch.dict(os.environ, {"SMERKIL_API_KEY": "unit-test"}, clear=False)
        env.start()
        self.addCleanup(env.stop)

    def test_event_sequence(self):
        events = []
        result = self._agent(events).run("list the dir", max_turns=2)
        self.assertEqual(result, "done")
        kinds = [k for k, _ in events]
        self.assertIn("turn_start", kinds)
        self.assertIn("tool_start", kinds)
        self.assertIn("tool_end", kinds)
        self.assertIn("usage", kinds)
        self.assertEqual(kinds[-1], "final")
        tool_start = next(p for k, p in events if k == "tool_start")
        self.assertEqual(tool_start["name"], "list_dir")
        tool_end = next(p for k, p in events if k == "tool_end")
        self.assertTrue(tool_end["ok"])
        self.assertEqual(next(p for k, p in events if k == "final")["text"], "done")

    def test_broken_ui_callback_does_not_break_the_run(self):
        cfg = AgentConfig(name="demo", model="m", tools=["list_dir"])
        def _explode(kind, payload):
            raise RuntimeError("ui is broken")

        agent = Agent(cfg, self.ws, on_event=_explode)
        agent.client.chat = _stub_chat([
            {"choices": [{"message": {"role": "assistant", "content": "fine"},
                          "finish_reason": "stop"}],
             "usage": {}, "model": "m"}])
        self.assertEqual(agent.run("hi", max_turns=1), "fine")


# ---------------- CLI surfaces ----------------
class TestProviderQuirks(unittest.TestCase):
    def test_gemini_thought_signature_survives_reassembly(self):
        from smerkil.llm import LLMClient
        msg = LLMClient._assemble(
            ["ok"],
            {0: {"id": "call_1", "type": "function",
                 "function": {"name": "list_dir", "arguments": "{}"},
                 "extra_content": {"google": {"thought_signature": "sig"}}}},
            "assistant", {}, "tool_calls", "gemini-3.5-flash-lite")
        call = msg["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(call["extra_content"]["google"]["thought_signature"], "sig",
                         "Gemini rejects the next turn without its signature")

    def test_parallel_tool_calls_without_index_stay_separate(self):
        """Gemini's compat layer streams tool calls with only an id; keying on
        `index` merged them into one call named "list_dirlist_dir"."""
        import json
        from smerkil.llm import LLMClient

        class FakeResp:
            def __init__(self, data):
                self.data = data

            def read(self, n):
                out, self.data = self.data[:n], self.data[n:]
                return out

            def close(self):
                pass

        def sse(obj):
            return ("data: " + json.dumps(obj) + "\n\n").encode()

        data = b"".join([
            sse({"choices": [{"delta": {"tool_calls": [
                {"id": "a", "type": "function",
                 "function": {"name": "list_dir", "arguments": '{"pa'}}]}}]}),
            sse({"choices": [{"delta": {"tool_calls": [
                {"id": "a", "function": {"arguments": 'th":"."}'}}]}}]}),
            sse({"choices": [{"delta": {"tool_calls": [
                {"id": "b", "type": "function",
                 "function": {"name": "list_dir", "arguments": '{"path":"traces"}'}}]}}]}),
            b"data: [DONE]\n\n",
        ])
        out = LLMClient("http://x/v1", "k")._read_sse(FakeResp(data), None)
        calls = out["choices"][0]["message"]["tool_calls"]
        self.assertEqual([c["function"]["name"] for c in calls],
                         ["list_dir", "list_dir"])
        self.assertEqual([c["function"]["arguments"] for c in calls],
                         ['{"path":"."}', '{"path":"traces"}'])

    def test_error_text_is_one_readable_line(self):
        from smerkil.ui import brief_error
        out = brief_error('LLM failed: HTTP 404: [{"error": {"code": 404, '
                          '"message": "This model is no longer available."}}]', 80)
        self.assertEqual(out, "HTTP 404: This model is no longer available.")
        self.assertLessEqual(len(brief_error("x" * 300, 40)), 40)


class TestBrandTheme(unittest.TestCase):
    def _console(self, width=80):
        import io
        from smerkil.ui import Console, Theme
        t = Theme(enabled=True, unicode_ok=True)
        t.width = width
        return Console(theme=t, stream=io.StringIO())

    def test_accent_is_the_site_green(self):
        from smerkil.ui import Theme
        t = Theme(enabled=True, unicode_ok=True)
        self.assertEqual(t.PALETTE["accent"].lower(), "#22c55e")

    def test_gradient_colours_every_visible_character(self):
        c = self._console()
        out = c.theme.gradient("SMERKIL")
        self.assertEqual(c.visible_len(out), 7)
        self.assertGreater(out.count("\033["), 7)

    def test_tool_rail_never_wraps(self):
        c = self._console(width=40)
        c.tool_start("read_file", 'path="/a/very/long/path/that/keeps/going/forever.txt"')
        c.tool_end("read_file", True, "x" * 200, ms=12)
        for line in c.stream.getvalue().splitlines():
            self.assertLess(c.visible_len(line), 40, line)

    def test_non_tty_spinner_prints_one_plain_line(self):
        c = self._console()
        with c.spinner(""):
            pass
        out = c.stream.getvalue()
        self.assertIn("…", out)
        self.assertEqual(out.count("\n"), 1, "no animation frames without a TTY")
        self.assertNotIn("\r", out)


class TestBoxGeometry(unittest.TestCase):
    def test_box_never_exceeds_the_terminal_width(self):
        from smerkil.ui import Console, Theme
        t = Theme(enabled=False, unicode_ok=True)
        t.width = 60
        import io
        buf = io.StringIO()
        c = Console(stream=buf, theme=t)
        c.box("status", [f"{'agent'}    /a/very/long/path/that/keeps/going/on/and/on", "model  x"])
        lines = [ln for ln in buf.getvalue().splitlines() if ln]
        widths = {c.visible_len(ln) for ln in lines}
        self.assertEqual(len(widths), 1, f"uneven box: {[(c.visible_len(l), l) for l in lines]}")
        self.assertLessEqual(widths.pop(), 60, "box wider than the terminal")


class TestInitCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.cwd)
        self.env = patch.dict(os.environ, {"SMERKIL_HOME": str(self.root / "home")},
                              clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_list_providers_needs_no_terminal(self):
        from smerkil.cli import main
        with patch.object(sys, "argv", ["smerkil", "init", "--list-providers"]):
            with patch("sys.stdout", io.StringIO()) as out:
                code = main()
        self.assertEqual(code, 0)
        self.assertIn("Google AI Studio", out.getvalue())
        self.assertIn("Custom endpoint", out.getvalue())

    def test_non_interactive_init_writes_agent_and_credential(self):
        from smerkil.cli import main
        probe = patch("smerkil.cli.probe_endpoint",
                      return_value=(True, "reachable", ["gemini-2.5-flash"]))
        with probe, patch.object(sys, "argv", [
                    "smerkil", "init", "tester",
                    "--base-url", "https://generativelanguage.googleapis.com/v1beta",
                    "--model", "gemini-2.5-flash",
                    "--key", "AIza-unit-test-key"]):
            with patch("sys.stdout", io.StringIO()):
                code = main()
        self.assertEqual(code, 0)
        text = (self.root / "home" / "agents" / "tester" / "agent.yaml").read_text()
        self.assertIn("base_url: https://generativelanguage.googleapis.com/v1beta/openai", text)
        self.assertIn("model: gemini-2.5-flash", text)
        self.assertIn("api_key_env: GEMINI_API_KEY", text)
        self.assertEqual(lookup_api_key("GEMINI_API_KEY"),
                         "AIza-unit-test-key")
        self.assertEqual(os.environ.get("GEMINI_API_KEY"), None,
                         "stored keys must not leak into the env of other processes")
        # a bare `smerkil` must open the agent the user just set up
        self.assertEqual((self.root / "home" / "current").read_text().strip(), "tester")
        from smerkil.providers import default_agent_name
        self.assertEqual(default_agent_name(), "tester")

    def test_non_interactive_init_reports_a_dead_endpoint(self):
        from smerkil.cli import main
        probe = patch("smerkil.cli.probe_endpoint",
                      return_value=(False, "endpoint rejected the key (HTTP 401)", []))
        with probe, patch.object(sys, "argv", [
                "smerkil", "init", "dead", "--base-url", "https://api.groq.com/openai/v1",
                "--key", "bad"]):
            with patch("sys.stdout", io.StringIO()) as out:
                code = main()
        self.assertEqual(code, 1)
        self.assertIn("401", out.getvalue())

    def test_bare_invocation_without_agent_reports_cleanly(self):
        from smerkil.cli import main
        with patch.object(sys, "argv", ["smerkil"]):
            with patch("sys.stdin") as stdin, patch("sys.stdout", io.StringIO()) as out:
                stdin.isatty.return_value = False
                code = main()
        self.assertEqual(code, 2)
        self.assertIn("smerkil init", out.getvalue())

    def test_chat_help_exists_for_new_flags(self):
        from smerkil.cli import main
        with patch.object(sys, "argv", ["smerkil", "--help"]):
            with patch("sys.stdout", io.StringIO()) as out:
                with self.assertRaises(SystemExit):
                    main()
        text = out.getvalue()
        self.assertIn("--base-url", text)
        self.assertIn("init", text)
        self.assertIn("ui", text)


if __name__ == "__main__":
    unittest.main()
