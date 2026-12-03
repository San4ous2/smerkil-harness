"""Just enough syntax colouring for fenced code blocks.

A full grammar per language is not worth the maintenance in a stdlib-only tool;
what people actually notice is strings, comments, numbers and keywords carrying
different colours. That is a single regex over alternatives, one pass per line.
"""
import re
from typing import List

KEYWORDS = {
    "python": """and as assert async await break class continue def del elif else except
        False finally for from global if import in is lambda None nonlocal not or pass
        raise return True try while with yield self""",
    "js": """async await break case catch class const continue debugger default delete do
        else export extends finally for from function if implements import in instanceof
        interface let new null of return static super switch this throw true false try
        typeof undefined var void while yield""",
    "go": """break case chan const continue default defer else fallthrough for func go goto
        if import interface map nil package range return select struct switch type var
        true false""",
    "rust": """as async await break const continue crate dyn else enum extern false fn for
        if impl in let loop match mod move mut pub ref return self Self static struct
        super trait true type unsafe use where while""",
    "sh": """alias break case cd continue do done echo elif else esac exit export fi for
        function if in local return set source then until while""",
    "json": """true false null""",
    "sql": """select from where insert into values update set delete create table drop
        alter add index join left right inner outer on group by order limit as and or not
        null""",
}

ALIASES = {
    "py": "python", "python3": "python", "javascript": "js", "jsx": "js",
    "ts": "js", "tsx": "js", "typescript": "js", "node": "js",
    "golang": "go", "rs": "rust", "bash": "sh", "shell": "sh", "zsh": "sh",
    "console": "sh", "ps1": "sh", "powershell": "sh",
}

COMMENT_START = {"python": "#", "sh": "#", "sql": "--", "json": None,
                 "js": "//", "go": "//", "rust": "//"}

C_STRING = r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
PY_STRING = r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|' + C_STRING

_cached: dict = {}


def _grammar(lang: str):
    key = ALIASES.get(lang.lower(), lang.lower())
    if key in _cached:
        return _cached[key]
    words = KEYWORDS.get(key, KEYWORDS["js"])
    kw = "|".join(sorted({w for w in words.split()}, key=len, reverse=True))
    string = PY_STRING if key == "python" else C_STRING
    parts: List[str] = []
    comment = COMMENT_START.get(key, "//")
    if comment:
        parts.append(rf"(?P<comment>{re.escape(comment)}.*$)")
    parts.append(rf"(?P<string>{string})")
    parts.append(r"(?P<number>\b(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\b)")
    if kw:
        parts.append(rf"(?P<keyword>\b(?:{kw})\b)")
    compiled = re.compile("|".join(parts))
    _cached[key] = (compiled, key)
    return _cached[key]


def paint(line: str, lang: str, theme) -> str:
    """Colour one line of code. Returns the line unchanged when colour is off."""
    if not getattr(theme, "enabled", False) or not line.strip():
        return line
    pattern, key = _grammar(lang)
    out: List[str] = []
    last = 0
    for match in pattern.finditer(line):
        if match.start() > last:
            out.append(line[last:match.start()])
        token = match.group(0)
        kind = match.lastgroup
        if kind == "comment":
            out.append(theme.faint(token))
        elif kind == "string":
            out.append(theme.rgb("#9AE6B4", token))
        elif kind == "number":
            out.append(theme.rgb("#FBBF24", token))
        else:
            out.append(theme.rgb("#7DD3FC", token))
        last = match.end()
    out.append(line[last:])
    return "".join(out)
