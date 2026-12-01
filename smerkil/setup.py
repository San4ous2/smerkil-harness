"""Interactive first-run setup: pick a provider, paste ANY base URL, store the
key, prove the endpoint answers before we ever claim it works.

Design rules learned the hard way:
- A key that "doesn't work" is usually a wrong base URL (Google AI Studio keys
  need the /v1beta/openai compatibility path). We normalize and verify.
- Nothing is reported as working until a real /models probe OR a real chat
  round-trip succeeded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

from .providers import (
    PROVIDERS,
    detect_provider,
    mask_key,
    normalize_base_url,
    probe_endpoint,
    provider_by_id,
    save_credential,
    set_current_agent,
    update_agent_yaml,
)
from .ui import Console


def agent_home() -> Path:
    return Path(os.environ.get("SMERKIL_HOME") or (Path.home() / ".smerkil")) / "agents"


def resolve_agent_dir(name: Optional[str] = None) -> Path:
    """Where an agent lives.

    An existing agent wins (./<name>, then <SMERKIL_HOME>/agents/<name>);
    a new one is created in the global store, never as a stray ./<name>.
    """
    if name:
        local = Path.cwd() / name
        if (local / "agent.yaml").exists():
            return local
        global_dir = agent_home() / name
        if (global_dir / "agent.yaml").exists():
            return global_dir
        return global_dir
    if (Path.cwd() / "agent.yaml").exists():
        return Path.cwd()
    local_default = Path.cwd() / "default"
    if (local_default / "agent.yaml").exists():
        return local_default
    return agent_home() / "default"


def scaffold(agent_dir: Path, name: str, role: str = "general") -> Path:
    """Create agent.yaml/evals.yaml/workspace if missing (never overwrites)."""
    from .cli import TEMPLATE_AGENT_YAML, TEMPLATE_EVALS_YAML, ROLE_PRESETS

    agent_dir = Path(agent_dir)
    (agent_dir / "workspace").mkdir(parents=True, exist_ok=True)
    cfg_path = agent_dir / "agent.yaml"
    if not cfg_path.exists():
        preset = ROLE_PRESETS.get(role, {})
        text = TEMPLATE_AGENT_YAML.format(name=name)
        if preset.get("tools"):
            import re as _re
            text = _re.sub(r"^tools: \[.*\]$",
                           "tools: [" + ", ".join(preset["tools"]) + "]",
                           text, count=1, flags=_re.M)
        cfg_path.write_text(text, encoding="utf-8")
    evals_path = agent_dir / "evals.yaml"
    if not evals_path.exists():
        evals_path.write_text(TEMPLATE_EVALS_YAML.format(name=name), encoding="utf-8")
    mem = agent_dir / "workspace" / "memory.md"
    if not mem.exists():
        mem.write_text("", encoding="utf-8")
    return cfg_path


def _current_values(cfg_path: Path) -> Tuple[str, str, str]:
    """(base_url, model, api_key_env) currently in agent.yaml, best-effort."""
    base_url = model = key_env = ""
    if cfg_path.exists():
        try:
            from .config import load_config_text
            data = load_config_text(cfg_path.read_text(encoding="utf-8"))
            base_url = str(data.get("base_url", "") or "")
            model = str(data.get("model", "") or "")
            key_env = str(data.get("api_key_env", "") or "")
        except Exception:
            pass
    return base_url, model, key_env


def run_wizard(console: Console, agent_dir: Optional[Path] = None,
               name: str = "default", plain: bool = False) -> Path:
    """Walk the user through provider → base URL → key → model → verify.

    Returns the agent directory. Raises SystemExit only on hard failures
    (unwritable path), so the caller decides what to do next.
    """
    t = console.theme
    agent_dir = Path(agent_dir) if agent_dir else resolve_agent_dir(name)
    cfg_path = scaffold(agent_dir, name)
    cur_url, cur_model, cur_env = _current_values(cfg_path)

    console.line()
    console.rule("setup")
    console.hint("A key alone is not enough — the harness also needs the API base URL.")
    console.line()

    # ---- 1. provider ----
    labels = [p["label"] for p in PROVIDERS]
    if cur_url:
        labels = labels + ["Keep current configuration"]
    choice = console.menu(
        "Which provider are you using?",
        labels,
        default=0,
        footer="pick 'Custom endpoint' for a self-hosted router or anything not listed",
    )
    keep_current = cur_url and choice == len(PROVIDERS)
    if keep_current:
        provider = detect_provider(cur_url) or provider_by_id("custom") or {}
        base_url = normalize_base_url(cur_url)
    else:
        provider = PROVIDERS[choice]
        pid = provider["id"]

        # ---- 2. base URL (always confirmable, presets pre-filled) ----
        suggested = provider.get("base_url", "")
        console.line()
        console.hint(f"endpoint: {suggested or '(enter your own)'}")
        if provider.get("hint"):
            console.hint(f"note: {provider['hint']}")
        raw = console.ask("Base URL (enter to accept)", default=suggested or "")
        base_url = normalize_base_url(raw, pid)
        default_provider = detect_provider(base_url)
        if default_provider and not provider.get("base_url"):
            provider = default_provider
        if base_url != (raw or "").strip().rstrip("/"):
            console.hint(f"normalized to: {base_url}")

    # ---- 3. API key ----
    key_env = (provider.get("key_env") or "SMERKIL_API_KEY")
    needs_key = provider.get("needs_key", True)
    api_key = os.environ.get(key_env, "") or ""
    if not api_key:
        from .providers import lookup_api_key
        api_key = lookup_api_key(key_env, agent_dir)
    if needs_key:
        console.line()
        if api_key:
            console.hint(f"found an existing key for {key_env} ({mask_key(api_key)})")
            if not console.confirm(f"Use this key for {key_env}?", default=True):
                api_key = ""
        while not api_key:
            api_key = console.ask(
                f"API key (stored in {key_env}, never printed back)",
                secret=True,
                validate=lambda v: None if v.strip() else "paste a key, or press Ctrl-C to skip",
            ).strip()
            if api_key and key_env == "SMERKIL_API_KEY":
                custom_env = console.ask("Name of the env var for this key",
                                         default="SMERKIL_API_KEY")
                if custom_env.strip():
                    key_env = custom_env.strip()
    else:
        api_key = api_key or "local"

    # ---- 4. model ----
    console.line()
    models: List[str] = list(provider.get("models") or [])
    ok, message, live_models = probe_endpoint(base_url, api_key if needs_key else "")
    if ok:
        console.line("  " + t.ok(t.glyph("check")) + " " + t.text(message))
        if live_models:
            prefer = [m for m in models if m in live_models]
            extra = [m for m in live_models if m not in prefer]
            models = prefer + extra[:40]
    else:
        console.line("  " + t.warn(t.glyph("cross")) + " " + t.warn(message))
        console.hint("  endpoint unverified — check the base URL, then retry with: smerkil doctor")

    if models:
        options = models[:12] + ["(enter a model name manually)"]
        idx = console.menu("Which model?", options, default=0)
        model = (console.ask("Model name", default=cur_model or models[0])
                 if idx == len(options) - 1 else options[idx])
    else:
        model = console.ask("Model name", default=cur_model or "gpt-4o-mini")

    # ---- 5. persist ----
    update_agent_yaml(cfg_path, {"base_url": base_url, "model": model,
                                 "api_key_env": key_env})
    saved_to = ""
    if needs_key and api_key and api_key != "local":
        try:
            saved_to = str(save_credential(key_env, api_key))
        except ValueError as e:
            console.line("  " + t.err(f"could not store key: {e}"))

    console.line()
    set_current_agent(cfg_path.parent.name)
    rows = [f"{t.muted('provider')}  {t.text(provider.get('label', 'custom'))}",
            f"{t.muted('endpoint')}  {t.accent(base_url)}",
            f"{t.muted('model')}     {t.accent2(model)}",
            f"{t.muted('key')}       {t.text(key_env)} {t.muted(mask_key(api_key))}",
            f"{t.muted('agent')}     {t.text(str(cfg_path))}"]
    if saved_to:
        rows.append(f"{t.muted('credential')} {t.text(saved_to)} (chmod 600)")
    console.box("saved", rows)

    # ---- 6. real round-trip (the only claim worth making) ----
    if console.theme.enabled:
        if console.confirm("Send a test message now to prove it answers?", default=True):
            _smoke_test(console, base_url, api_key if needs_key else "local", model)
    return agent_dir


def _smoke_test(console: Console, base_url: str, api_key: str, model: str) -> bool:
    t = console.theme
    from .llm import LLMClient, LLMError

    client = LLMClient(base_url, api_key)
    spinner = console.spinner("asking the model for a one-line reply")
    spinner.start()
    try:
        out = client.chat({
            "model": model,
            "messages": [{"role": "user", "content": "Reply with exactly: SMERKIL READY"}],
            "temperature": 0,
        }, max_attempts=2)
        text = (out["choices"][0]["message"].get("content") or "").strip()
        served = out.get("model", model)
    except LLMError as e:
        spinner.stop()
        console.line("  " + t.err(t.glyph("cross") + " test failed: ") + t.err(str(e)[:300]))
        console.hint("  the endpoint answered with an error — the URL/model/key combo is off")
        return False
    except Exception as e:  # pragma: no cover - unexpected transport failure
        spinner.stop()
        console.line("  " + t.err(t.glyph("cross") + f" test failed: {type(e).__name__}: {e}"))
        return False
    spinner.stop()
    console.line("  " + t.ok(t.glyph("check") + " live reply")
                 + t.faint(f"  ({served}, {spinner.elapsed:.1f}s)"))
    console.line("  " + t.text(text.replace("\n", " ")[:200]))
    console.line()
    console.hint("ready — run: smerkil            (chat TUI)")
    console.hint("            smerkil doctor     (health check)")
    return True


def quick_provider_summary(agent_dir: Optional[Path] = None) -> str:
    """One-line 'provider · model · key' string for banners."""
    cfg_path = (Path(agent_dir) / "agent.yaml") if agent_dir else None
    if not cfg_path or not cfg_path.exists():
        return ""
    base_url, model, key_env = _current_values(cfg_path)
    if not base_url:
        return ""
    provider = detect_provider(base_url)
    label = provider["label"] if provider else base_url
    key_state = "key set" if (os.environ.get(key_env) or key_env == "") else "no key"
    try:
        from .providers import lookup_api_key
        if lookup_api_key(key_env):
            key_state = "key set"
    except Exception:
        pass
    return f"{label} {json.dumps(model)} {key_state}" if model else f"{label} {key_state}"
