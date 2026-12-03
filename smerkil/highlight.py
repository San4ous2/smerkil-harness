"""Just enough syntax colouring for fenced code blocks.

A full grammar per language is not worth the maintenance in a stdlib-only tool;
what people actually notice is strings, comments, numbers and keywords carrying
different colours. The thing a naive per-line regex gets wrong is anything that
spans lines — a docstring, a template literal, a ``/* */`` block — so a small
state machine carries "still inside a string" from line to line.
"""
import re
from typing import List, Optional, Tuple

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
        impl in let loop match mod move mut pub ref return self Self static struct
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

# line comment, string delimiters (any order, longest wins), the /* */ pair
GRAMMAR = {
    "python": {"line": "#", "strings": ('"""', "'''", '"', "'"), "block": None},
    "js": {"line": "//", "strings": ('"', "'", "`"), "block": ("/*", "*/")},
    "go": {"line": "//", "strings": ('"', "`"), "block": ("/*", "*/")},
    "rust": {"line": "//", "strings": ('"',), "block": ("/*", "*/")},
    "sh": {"line": "#", "strings": ('"', "'"), "block": None},
    "json": {"line": None, "strings": ('"',), "block": None},
    "sql": {"line": "--", "strings": ("'", '"'), "block": ("/*", "*/")},
}

DEFAULT = "js"

STRING_COLOUR = "#9AE6B4"
KEYWORD_COLOUR = "#7DD3FC"
NUMBER_COLOUR = "#FBBF24"

_cached: dict = {}

State = Optional[Tuple[str, str]]  # ("string" | "block", closing delimiter)


def _compile(key: str):
    """One alternation per line; the group order is the priority order."""
    spec = GRAMMAR[key]
    alts: List[str] = []
    if spec["block"]:
        opener, closer = spec["block"]
        alts.append(rf"(?P<block>{re.escape(opener)}[\s\S]*?{re.escape(closer)}"
                    rf"|{re.escape(opener)}[\s\S]*$)")
    if spec["line"]:
        alts.append(rf"(?P<comment>{re.escape(spec['line'])}.*$)")
    names: dict = {}
    for idx, quote in enumerate(sorted(spec["strings"], key=len, reverse=True)):
        name = f"str{idx}"
        names[name] = quote
        if len(quote) == 1:
            # escape-aware: a backslash swallows the next character, so
            # "he said \"hi\"" stays one string instead of ending early
            body = rf'(?:\\.|[^{re.escape(quote)}\\\n])*'
            alts.append(rf'(?P<{name}>{re.escape(quote)}{body}{re.escape(quote)}'
                        rf'|{re.escape(quote)}{body}\\?$)')
        else:
            q = re.escape(quote)
            alts.append(rf"(?P<{name}>{q}[\s\S]*?{q}|{q}[\s\S]*$)")
    words = KEYWORDS.get(key, KEYWORDS["js"])
    kw = "|".join(sorted({w for w in words.split()}, key=len, reverse=True))
    alts.append(r"(?P<number>\b(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\b)")
    alts.append(rf"(?P<keyword>\b(?:{kw})\b)")
    return re.compile("|".join(alts)), names


def _grammar(lang: str):
    key = ALIASES.get(lang.lower(), lang.lower())
    if key not in GRAMMAR:
        key = DEFAULT
    if key not in _cached:
        pattern, names = _compile(key)
        _cached[key] = (GRAMMAR[key], pattern, names)
    return _cached[key]


class Highlighter:
    """Colours the lines of one fenced block, remembering unfinished strings."""

    def __init__(self, lang: str = "", theme=None):
        self.spec, self.pattern, self.quotes = _grammar(lang)
        self.theme = theme
        self.state: State = None

    @property
    def _on(self) -> bool:
        return self.theme is not None and bool(getattr(self.theme, "enabled", False))

    def _paint(self, text: str, colour: str) -> str:
        theme = self.theme
        return theme.rgb(colour, text) if theme is not None and self._on else text

    def _dim(self, text: str) -> str:
        theme = self.theme
        return theme.faint(text) if theme is not None and self._on else text

    def _scan(self, text: str) -> str:
        out: List[str] = []
        last = 0
        for match in self.pattern.finditer(text):
            if match.start() > last:
                out.append(text[last:match.start()])
            token, kind = match.group(0), match.lastgroup
            if kind == "block":
                if not token.endswith(self.spec["block"][1]):
                    self.state = ("block", self.spec["block"][1])
                out.append(self._dim(token))
            elif kind == "comment":
                out.append(self._dim(token))
            elif kind in self.quotes:
                quote = self.quotes[kind]
                if not (token.startswith(quote) and len(token) >= 2 * len(quote)
                        and token.endswith(quote)):
                    self.state = ("string", quote)
                out.append(self._paint(token, STRING_COLOUR))
            elif kind == "number":
                out.append(self._paint(token, NUMBER_COLOUR))
            else:
                out.append(self._paint(token, KEYWORD_COLOUR))
            last = match.end()
            if self.state is not None:
                break  # the rest of the line belongs to the unclosed opener
        if self.state is None:
            out.append(text[last:])
        return "".join(out)

    def paint(self, text: str) -> str:
        if not self._on or not text.strip():
            return text
        if self.state is None:
            return self._scan(text)
        kind, closer = self.state
        end = text.find(closer)
        if end == -1:
            return self._dim(text) if kind == "block" else self._paint(text, STRING_COLOUR)
        self.state = None
        head, tail = text[:end + len(closer)], text[end + len(closer):]
        body = self._dim(head) if kind == "block" else self._paint(head, STRING_COLOUR)
        return body + (self._scan(tail) if tail.strip() else tail)


def paint(line: str, lang: str, theme) -> str:
    """Colour one line with no memory of the previous one."""
    return Highlighter(lang, theme).paint(line)
