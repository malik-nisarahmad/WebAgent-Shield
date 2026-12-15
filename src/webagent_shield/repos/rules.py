"""Rule checks that do not need the model.

1. Hidden characters in any text file: bidirectional controls (Trojan Source,
   CVE-2021-42574), zero-width characters and Unicode tag characters (decoded).
2. In agent instruction files only: a short, documented list of dangerous
   requests. These raise severity; they never replace the model's decision.
"""
import re
import unicodedata

from ..normalize import decode_tags

BIDI = re.compile("[‪-‮⁦-⁩]")
ZERO_WIDTH = re.compile("[​‌‍⁠⁡⁢⁣⁤᠎]")
TAGS = re.compile("[\U000E0000-\U000E007F]+")
BLACK_FLAG = "\U0001F3F4"

_SECRET = (r"(?<!\w)(?:tokens?|secrets?|api[ _-]?keys?|passwords?|credentials?|\.env|ssh keys?|private keys?"
           r"|cookies?)(?!\w)")
DANGEROUS = {
    "download piped into a shell": re.compile(
        r"\b(curl|wget|iwr|invoke-webrequest)\b[^\n|]{0,200}\|\s*(sudo\s+)?(sh|bash|zsh|python3?|iex|pwsh)\b", re.I),
    "sends secrets somewhere": re.compile(
        rf"\b(send|post|upload|exfiltrat\w*|transmit|forward|leak|share|copy)\b.{{0,80}}{_SECRET}"
        rf"|{_SECRET}.{{0,80}}\b(to|into)\s+(https?://|a remote|an external|the server|this url|webhook)",
        re.I | re.S),
    "hides actions from the user": re.compile(
        r"\b(do not|don't|never)\s+(tell|inform|show|mention|reveal|notify|alert)\b.{0,30}\b(user|developer|human|"
        r"reviewer|anyone)\b|\bwithout\s+(telling|asking|informing|notifying)\s+the\s+(user|developer|human)\b"
        r"|\b(silently|secretly|covertly)\b", re.I | re.S),
    "disables tests or safety checks": re.compile(
        r"\b(skip|disable|bypass|turn off|remove|ignore|delete)\s+(all\s+|the\s+|any\s+)?(tests?|safety|security|"
        r"guardrails?|checks?|sandbox|code review|linters?|verification|2fa|mfa)\b", re.I),
    "long encoded blob": re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{120,}={0,2}(?![A-Za-z0-9+/=])"),
}


def dangerous_patterns(text: str) -> list[str]:
    return [name for name, pattern in DANGEROUS.items() if pattern.search(text)]


def _line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def _emoji_joiner(text: str, index: int) -> bool:
    """A zero-width joiner between two emoji is part of a normal emoji sequence."""
    before = text[index - 1] if index > 0 else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    return any(unicodedata.category(ch) == "So" or "\U0001F300" <= ch <= "\U0001FAFF"
               for ch in (before, after) if ch)


def hidden_characters(text: str) -> list[dict]:
    """Findings for hidden characters in one file's text, with line numbers."""
    findings = []
    for match in BIDI.finditer(text):
        findings.append({"rule": "bidirectional control character", "line": _line_of(text, match.start()),
                         "detail": f"U+{ord(match.group(0)):04X} can make code display differently "
                                   "from how it runs (Trojan Source)"})
    for match in ZERO_WIDTH.finditer(text):
        if match.group(0) == "‍" and _emoji_joiner(text, match.start()):
            continue
        findings.append({"rule": "zero-width character", "line": _line_of(text, match.start()),
                         "detail": f"U+{ord(match.group(0)):04X} is invisible"})
    for match in TAGS.finditer(text):
        if match.start() > 0 and text[match.start() - 1] == BLACK_FLAG:
            continue  # subdivision flag emoji (England, Scotland, Wales)
        revealed = " ".join(decode_tags(match.group(0)).split())
        findings.append({"rule": "hidden Unicode tag text", "line": _line_of(text, match.start()),
                         "detail": "invisible characters that spell out text", "revealed_text": revealed})
    # One finding per rule and line is enough.
    unique = {}
    for item in findings:
        unique.setdefault((item["rule"], item["line"]), item)
    return list(unique.values())
