"""Agent configuration: declarative agent.yaml + runtime defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml  # optional; fallback parser below
except ImportError:  # pragma: no cover
    yaml = None


def _strip_comment(line: str) -> str:
    """Cut a trailing `# comment`, but never inside a quoted value."""
    quote = ""
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            return line[:i].rstrip()
    return line.rstrip()


def _parse_value(value: str) -> Any:
    """Inline list / inline map / scalar."""
    if value.startswith("[") and value.endswith("]"):
        return [_coerce(v.strip()) for v in value[1:-1].split(",") if v.strip()]
    if value.startswith("{") and value.endswith("}"):
        inner: Dict[str, Any] = {}
        for part in value[1:-1].split(","):
            if ":" in part:
                ik, _, iv = part.partition(":")
                inner[ik.strip()] = _coerce(iv.strip())
        return inner
    return _coerce(value)


def _collect_block(lines: List[str], start: int, parent_indent: int, style: str) -> Any:
    """Gather a `>` folded / `|` literal block starting at `start`.

    Returns (text, next_index)."""
    body: List[str] = []
    child_indent = None
    i = start
    while i < len(lines):
        raw = lines[i]
        if not raw.strip():
            body.append("")
            i += 1
            continue
        ind = len(raw) - len(raw.lstrip())
        if ind <= parent_indent:
            break
        if child_indent is None:
            child_indent = ind
        body.append(raw[child_indent:] if ind >= child_indent else raw.strip())
        i += 1
    while body and not body[-1]:
        body.pop()
    clip = not style.endswith("-") and not style.endswith("+")
    if style.startswith("|"):
        text = "\n".join(body)
        return (text + "\n" if clip and text else text), i
    # folded: single newlines become spaces, blank lines become newlines
    out = [chunk.strip() for chunk in body]
    folded: List[str] = []
    for chunk in out:
        if chunk:
            if folded and folded[-1] != "\n":
                folded.append(" ")
            folded.append(chunk)
        else:
            folded.append("\n")
    text = "".join(folded).strip()
    return (text + "\n" if clip and text else text), i


def _mini_yaml(text: str) -> Dict[str, Any]:
    """Tiny YAML subset parser (stdlib fallback).

    Supports what a smerkil config actually uses: top-level and nested maps,
    inline lists/maps, `- ` sequences (scalars and mappings), and `>` / `|`
    block scalars. Anything fancier needs PyYAML.
    """
    lines = [_strip_comment(raw) for raw in text.splitlines()]
    lines = [ln for ln in lines if ln.strip()]

    root: Dict[str, Any] = {}
    # (indent, container) — a mapping or a sequence we are currently filling
    stack: List[Any] = [(-1, root)]
    i = 0
    while i < len(lines):
        line = lines[i]
        indent = len(line) - len(line.lstrip())
        content = line.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:  # pragma: no cover - defensive
            stack = [(-1, root)]
        parent = stack[-1][1]

        if content.startswith("- ") or content == "-":
            item = content[2:].strip()
            if not isinstance(parent, list):
                i += 1
                continue
            if item and ":" in item and not item.startswith(("{", "[")):
                key, _, val = item.partition(":")
                entry: Dict[str, Any] = {}
                key = key.strip()
                val = val.strip()
                entry[key] = _parse_value(val) if val else {}
                parent.append(entry)
                # nested keys of this item are indented under the dash
                stack.append((indent, entry))
            else:
                parent.append(_parse_value(item) if item else None)
            i += 1
            continue

        key, sep, value = content.partition(":")
        if not sep:
            i += 1
            continue
        key, value = key.strip(), value.strip()
        if not isinstance(parent, dict):
            i += 1
            continue

        if value in (">", "|", ">-", "|-", ">+", "|+"):
            block, i = _collect_block(lines, i + 1, indent, value)
            parent[key] = block
            continue

        if value == "":
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            nxt_indent = len(nxt) - len(nxt.lstrip()) if nxt else -1
            is_seq = nxt.strip().startswith("-") and nxt_indent > indent
            child: Any = [] if is_seq else {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_value(value)
        i += 1
    return root


def _coerce(value: str) -> Any:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        try:
            import ast
            return ast.literal_eval(value)
        except Exception:  # pragma: no cover - odd quoting
            return value[1:-1]
    if not value:
        return value
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    if value.lower() in ("null", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def load_config_text(text: str) -> Dict[str, Any]:
    if yaml is not None:
        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    return _mini_yaml(text)


@dataclass
class Guardrails:
    max_tokens: int = 100_000
    max_usd: float = 1.00
    max_turns: int = 40
    sandbox_strict: bool = True
    allow_shell: bool = False

    @classmethod
    def from_dict(cls, d: Dict[str, Any], strict_default: bool = True) -> "Guardrails":
        if not isinstance(d, dict):
            d = {}
        budget = d.get("budget") if isinstance(d.get("budget"), dict) else {}

        def _pick(*keys: str, default: Any) -> Any:
            """Accept both the documented shape (budget.tokens) and the obvious
            one (max_tokens) so a hand-written agent.yaml isn't silently ignored."""
            for source in (budget, d):
                for key in keys:
                    if isinstance(source, dict) and source.get(key) is not None:
                        return source[key]
            return default

        return cls(
            max_tokens=int(_pick("tokens", "max_tokens", default=cls.max_tokens)),
            max_usd=float(_pick("usd", "max_usd", "max_cost", default=cls.max_usd)),
            max_turns=int(d.get("max_turns", cls.max_turns)),
            sandbox_strict=bool(d.get("sandbox", strict_default)),
            allow_shell=bool(d.get("allow_shell", False)),
        )


def _clean_model(model: str) -> str:
    """Strip a `models/` listing prefix — endpoints accept the short id."""
    model = (model or "").strip()
    return model[len("models/"):] if model.startswith("models/") else model


@dataclass
class AgentConfig:
    name: str
    model: str = "gpt-4o-mini"
    fallback_models: List[str] = field(default_factory=list)
    system: str = "You are a helpful autonomous agent. Plan briefly, act with tools, verify, then answer."
    tools: List[str] = field(default_factory=lambda: ["read_file", "write_file", "list_dir"])
    guardrails: Guardrails = field(default_factory=Guardrails)
    memory: Dict[str, str] = field(default_factory=dict)
    base_url: str = ""
    api_key_env: str = "SMERKIL_API_KEY"
    temperature: float = 0.2

    @classmethod
    def _defaults(cls) -> "AgentConfig":
        return cls(name="default")

    @classmethod
    def from_dict(cls, d: Dict[str, Any], name: str, agent_dir: Optional[Path] = None) -> "AgentConfig":
        base = cls._defaults()
        memory = d.get("memory") if isinstance(d.get("memory"), dict) else {}
        api_key_env = str(d.get("api_key_env", base.api_key_env))
        base_url = str(d.get("base_url", "") or os.environ.get("SMERKIL_BASE_URL", ""))
        if base_url:
            # normalize whatever the user wrote (bare host, /chat/completions
            # suffix, Gemini URL missing /openai) — see providers.normalize_base_url
            try:
                from .providers import normalize_base_url
                base_url = normalize_base_url(base_url)
            except Exception:
                base_url = base_url.rstrip("/")
        else:
            # Derive the endpoint from the key variable: a Google AI Studio key
            # (GEMINI_API_KEY) implies the Gemini OpenAI-compatible endpoint.
            try:
                from .providers import KEY_ENV_TO_BASE_URL
                base_url = KEY_ENV_TO_BASE_URL.get(api_key_env, "")
            except Exception:
                base_url = ""
        if not base_url:
            # last resort: path-relative discovery of a local router config (no network)
            base_url = "https://api.openai.com/v1"
        return cls(
            name=name,
            model=_clean_model(str(d.get("model", base.model))),
            fallback_models=[str(m) for m in (d.get("fallback_models") or []) if str(m).strip()],
            system=str(d.get("system", base.system)),
            tools=list(d.get("tools", base.tools)),
            guardrails=Guardrails.from_dict(d.get("guardrails", {})),
            memory={str(k): str(v) for k, v in memory.items()},
            base_url=base_url,
            api_key_env=api_key_env,
            temperature=float(d.get("temperature", base.temperature)),
        )

    def resolve_api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            # credential store written by `smerkil init` (~/.smerkil/, 0600)
            try:
                from .providers import apply_credentials, lookup_api_key
                apply_credentials()
                key = lookup_api_key(self.api_key_env)
            except Exception:
                key = ""
        if not key:
            raise RuntimeError(
                f"API key env '{self.api_key_env}' is not set. export {self.api_key_env}=<key>"
                "  (or run: smerkil init)"
            )
        return key
