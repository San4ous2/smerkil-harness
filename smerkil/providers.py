"""Provider presets, base-URL handling and a local credential store.

Why this exists: the harness talks to ANY OpenAI-compatible endpoint, but a
user with a Google AI Studio key (or a self-hosted router) had no way to say
so. Here we keep the known-good base URLs for popular providers, normalize
whatever the user types, and store keys in one place that every command reads.

Nothing here ever prints a key.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------- provider presets ----------------
# key_env is the conventional env var; keys are also read from the credential
# store (~/.smerkil/credentials.env), so users never need to edit a shell rc.
PROVIDERS: List[Dict[str, Any]] = [
    {
        "id": "google",
        "label": "Google AI Studio (Gemini)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "models": ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro-preview"],
        "key_env": "GEMINI_API_KEY",
        "hint": "key from aistudio.google.com/apikey (starts with AIza…)",
    },
    {
        "id": "openai",
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        "key_env": "OPENAI_API_KEY",
        "hint": "platform.openai.com key (starts with sk-…)",
    },
    {
        "id": "openrouter",
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "models": ["openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet",
                   "deepseek/deepseek-chat"],
        "key_env": "OPENROUTER_API_KEY",
        "hint": "one key for many models (openrouter.ai/keys)",
    },
    {
        "id": "deepseek",
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "key_env": "DEEPSEEK_API_KEY",
    },
    {
        "id": "groq",
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        "key_env": "GROQ_API_KEY",
    },
    {
        "id": "mistral",
        "label": "Mistral",
        "base_url": "https://api.mistral.ai/v1",
        "models": ["mistral-small-latest", "mistral-large-latest"],
        "key_env": "MISTRAL_API_KEY",
    },
    {
        "id": "ollama",
        "label": "Ollama (local, no key)",
        "base_url": "http://localhost:11434/v1",
        "models": ["llama3.2", "qwen2.5-coder"],
        "key_env": "",
        "needs_key": False,
    },
    {
        "id": "custom",
        "label": "Custom endpoint (any OpenAI-compatible URL)",
        "base_url": "",
        "models": [],
        "key_env": "SMERKIL_API_KEY",
        "hint": "e.g. https://my-router.example.com/v1",
    },
]

# api_key_env name → default base URL. Lets `export GEMINI_API_KEY=…` alone be
# enough to point the harness at the right endpoint.
KEY_ENV_TO_BASE_URL: Dict[str, str] = {
    p["key_env"]: p["base_url"] for p in PROVIDERS if p.get("key_env") and p["base_url"]
}
KEY_ENV_TO_BASE_URL.setdefault("SMERKIL_API_KEY", "")

_KNOWN_HOSTS: Dict[str, str] = {
    "generativelanguage.googleapis.com": "google",
    "api.openai.com": "openai",
    "openrouter.ai": "openrouter",
    "api.deepseek.com": "deepseek",
    "api.groq.com": "groq",
    "api.mistral.ai": "mistral",
    "localhost": "ollama",
    "127.0.0.1": "ollama",
}


def provider_by_id(pid: str) -> Optional[Dict[str, Any]]:
    for p in PROVIDERS:
        if p["id"] == pid:
            return p
    return None


def detect_provider(base_url: str) -> Optional[Dict[str, Any]]:
    """Best-effort provider match for a base URL (None when unknown)."""
    if not base_url:
        return None
    host = re.sub(r"^[a-z]+://", "", base_url.strip().rstrip("/"))
    host = host.split("/")[0].split(":")[0].lower()
    pid = _KNOWN_HOSTS.get(host)
    if pid:
        return provider_by_id(pid)
    for p in PROVIDERS:
        if p["base_url"] and p["base_url"].rstrip("/") == base_url.strip().rstrip("/"):
            return p
    return None


def normalize_base_url(url: str, provider_id: str = "") -> str:
    """Turn whatever a human typed into a usable base URL.

    - empty input + known provider id → the preset URL
    - adds https:// when a bare host is given
    - strips trailing slashes and a pasted "/chat/completions" suffix
    - appends /openai for a Google Generative Language URL that lacks it
      (that suffix is what makes Gemini speak the OpenAI protocol at all)
    """
    url = (url or "").strip().strip('"').strip("'")
    if not url:
        preset = provider_by_id(provider_id) if provider_id else None
        return (preset or {}).get("base_url", "")
    if not re.match(r"^[a-z][a-z0-9+.-]*://", url, re.I):
        host = url.split("/", 1)[0].split(":", 1)[0].lower()
        scheme = "http" if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") else "https"
        url = f"{scheme}://{url}"
    url = url.rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    if "generativelanguage.googleapis.com" in url and not url.rstrip("/").endswith("/openai"):
        # /v1beta → /v1beta/openai ; a bare host → /v1beta/openai
        if re.search(r"/v\d+(alpha|beta)?$", url):
            url += "/openai"
        else:
            url = "https://generativelanguage.googleapis.com/v1beta/openai"
        url = url.replace("/openai/openai", "/openai")
    return url.rstrip("/")


# ---------------- credential store ----------------
def smerkil_home() -> Path:
    return Path(os.environ.get("SMERKIL_HOME") or (Path.home() / ".smerkil"))


def credentials_path() -> Path:
    return smerkil_home() / "credentials.env"


def _parse_env_file(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


# names apply_credentials() pulled out of credentials.env and pushed into
# os.environ — lets `smerkil doctor` say WHERE a key came from.
_INJECTED: set = set()


def credential_source(key_env: str) -> str:
    """"credential store", "environment" or "" for a key name."""
    if key_env in _INJECTED:
        return "credential store"
    if os.environ.get(key_env):
        return "environment"
    return ""


def current_agent_path() -> Path:
    return smerkil_home() / "current"


def set_current_agent(name: str) -> None:
    """Remember which agent a bare `smerkil` should open."""
    if not name:
        return
    path = current_agent_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name.strip() + "\n", encoding="utf-8")
    except OSError:
        pass


def known_agents() -> List[str]:
    root = smerkil_home() / "agents"
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and (p / "agent.yaml").exists())


def default_agent_name() -> str:
    """Explicit choice → the only configured agent → "default"."""
    try:
        name = current_agent_path().read_text(encoding="utf-8").strip()
    except OSError:
        name = ""
    if name and name in known_agents():
        return name
    names = known_agents()
    if len(names) == 1:
        return names[0]
    return "default"


def load_credentials(agent_dir: Optional[Path] = None) -> Dict[str, str]:
    """Merge credential sources, lowest precedence first.

    Order: global store → agent-local .env. Real process env always wins and
    is handled by callers via os.environ.
    """
    merged: Dict[str, str] = {}
    merged.update(_parse_env_file(credentials_path()))
    if agent_dir is not None:
        merged.update(_parse_env_file(Path(agent_dir) / ".env"))
    project_env = Path.cwd() / ".env"
    if project_env != credentials_path():
        merged.update(_parse_env_file(project_env))
    return merged


def apply_credentials(agent_dir: Optional[Path] = None) -> None:
    """Expose stored credentials through os.environ (never overwriting a set
    variable) so every code path that reads env keeps working unchanged."""
    for key, value in load_credentials(agent_dir).items():
        if value and not os.environ.get(key):
            os.environ[key] = value
            _INJECTED.add(key)


def lookup_api_key(env_name: str, agent_dir: Optional[Path] = None) -> str:
    if not env_name:
        return ""
    if os.environ.get(env_name):
        return os.environ[env_name]
    return load_credentials(agent_dir).get(env_name, "")


def save_credential(env_name: str, api_key: str) -> Path:
    """Persist a key in ~/.smerkil/credentials.env (0600). Returns the path."""
    env_name = env_name.strip()
    if not env_name or "=" in env_name or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", env_name):
        raise ValueError("env var name must look like GEMINI_API_KEY")
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _parse_env_file(path)
    data[env_name] = api_key.strip()
    body = ["# smerkil credential store — created by `smerkil init`",
            "# chmod 600, never committed; real environment variables win over this file", ""]
    body += [f"{k}={v}" for k, v in sorted(data.items())]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def mask_key(key: str) -> str:
    key = (key or "").strip()
    if not key:
        return "(none)"
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:4]}…{key[-4:]}"


# ---------------- agent.yaml patching ----------------
def update_agent_yaml(path: Path, values: Dict[str, Any]) -> None:
    """Set top-level scalar keys in agent.yaml without rewriting the file.

    Preserves comments/formatting: replaces an existing `key: value` line, or
    inserts a new line right after `name:` (or at the top for brand-new files).
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = text.splitlines()
    for key, value in values.items():
        rendered = f"{key}: {value}"
        pattern = re.compile(rf"^\s*{re.escape(key)}\s*:(?!\s*$)")
        replaced = False
        for i, line in enumerate(lines):
            if pattern.match(line) and not line.lstrip().startswith("#"):
                lines[i] = rendered
                replaced = True
                break
        if not replaced:
            # first pass: drop commented-out variants of the same key
            lines = [l for l in lines
                     if not re.match(rf"^\s*#\s*{re.escape(key)}\s*:", l)]
            insert_at = 1 if lines and lines[0].startswith("name:") else len(lines)
            lines.insert(insert_at, rendered)
    path.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")


def update_agent_tools(path: Path, tools: List[str]) -> None:
    """Replace the (single-line) `tools: [...]` list in agent.yaml."""
    text = Path(path).read_text(encoding="utf-8")
    new = "tools: [" + ", ".join(tools) + "]"
    if re.search(r"^tools:\s*\[", text, flags=re.M):
        text = re.sub(r"^tools:\s*\[.*\]\s*$", new, text, count=1, flags=re.M)
    else:
        text = text.rstrip("\n") + "\n" + new + "\n"
    Path(path).write_text(text, encoding="utf-8")


# Model ids that exist in a /models listing but can never serve a chat
# completion. Google returns "models/gemini-2.5-flash"; the API accepts the
# short form everywhere, so normalise it here instead of storing the prefix.
_NON_CHAT_HINTS = ("tts", "embedding", "embed", "image", "aqa", "rerank",
                   "whisper", "moderation", "dall-e", "voice", "transcribe")


def clean_model_ids(ids: List[str]) -> List[str]:
    out: List[str] = []
    for raw in ids:
        mid = str(raw).strip()
        if mid.startswith("models/"):
            mid = mid[len("models/"):]
        if not mid or mid in out:
            continue
        low = mid.lower()
        if any(h in low for h in _NON_CHAT_HINTS):
            continue
        out.append(mid)
    return out


def strip_model_prefix(model: str) -> str:
    """`models/gemini-2.5-flash` → `gemini-2.5-flash`."""
    model = (model or "").strip()
    return model[len("models/"):] if model.startswith("models/") else model


def probe_endpoint(base_url: str, api_key: str = "", timeout: float = 10.0
                   ) -> Tuple[bool, str, List[str]]:
    """GET {base_url}/models. Returns (ok, human message, model ids)."""
    import json as _json
    import urllib.error
    import urllib.request

    base = normalize_base_url(base_url)
    if not base:
        return False, "no base URL set", []
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base + "/models", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = _json.loads(resp.read().decode(errors="replace"))
        data = body.get("data") if isinstance(body, dict) else None
        if isinstance(data, list):
            ids = [str(m.get("id", "")) for m in data if isinstance(m, dict)]
            ids = clean_model_ids(ids)
            return True, f"{len(ids)} model(s)", ids
        models = body.get("models") if isinstance(body, dict) else None
        if isinstance(models, list):  # some gateways nest it
            ids = [str(m.get("name", m)) if isinstance(m, dict) else str(m)
                   for m in models]
            ids = clean_model_ids(ids)
            return True, f"{len(ids)} model(s)", ids
        return True, "model list not in OpenAI format", []
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode(errors="replace")[:200]
        except Exception:
            pass
        if e.code in (401, 403):
            return False, f"HTTP {e.code} — endpoint is up, the API key was rejected", []
        return False, f"HTTP {e.code} — {detail or e.reason}", []
    except Exception as e:  # DNS, TLS, timeout, connection refused
        return False, f"{type(e).__name__}: {e}", []
