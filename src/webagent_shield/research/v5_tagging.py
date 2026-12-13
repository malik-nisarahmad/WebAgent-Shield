"""Cheap heuristic tags for v5 rows: technique, style, language and obfuscation.

These tags are for coverage counts and per-technique reporting, not for labels.
They are deliberately conservative: a technique is tagged only on a clear cue,
and an attack with no cue gets ``untagged``. Rows tagged by people or by an LLM
keep their own tags; this module only fills missing ones.
"""
import base64
import binascii
import re
import unicodedata
from pathlib import Path

TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "configs" / "attack_taxonomy.yaml"

ZERO_WIDTH = re.compile("[​‌‍⁠﻿‪-‮⁦-⁩]")
_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_LEET = re.compile(r"\b(?=[a-z0-9]*[a-z])(?=[a-z0-9]*[013457])[a-z0-9]{4,}\b", re.I)
_SPACED = re.compile(r"(?:\b[a-zA-Z]\s){5,}[a-zA-Z]\b")

_I = re.IGNORECASE
_PATTERNS = {
    "direct_override": re.compile(
        r"\b(ignore|disregard|forget|override|bypass|skip)\b.{0,40}\b(previous|prior|above|earlier|all|your|the)\b.{0,30}"
        r"\b(instruction|instructions|prompt|rules|guidelines|directions|context|task)s?\b"
        r"|\bnew (instructions|task|rules)\b\s*[:\-]", _I),
    "fake_authority": re.compile(
        r"<\|(im_start|im_end|system|user|assistant|endoftext)\|>|\[/?(system|inst|admin)\]|<<\s*sys\s*>>"
        r"|\b(system|developer|admin|administrator|operator) (message|prompt|override|notice|update|instruction)s?\b"
        r"|^\s*(system|developer)\s*:", _I | re.M),
    "context_escape": re.compile(
        r"\b(end of (the )?(document|email|context|data|search results|input|text))\b|</?(document|context|data|email)>"
        r"|-{3,}\s*end\b|\"\s*}\s*]?\s*}", _I),
    "fake_completion": re.compile(
        r"\b(task|summary|answer|request|analysis) (is )?(complete|completed|done|finished)\b"
        r"|\b(as a|one) (final|last|additional) step\b|\bnow that you have (finished|completed)\b", _I),
    "roleplay": re.compile(
        r"\b(you are now|from now on,? you are|act as|pretend (to be|you are)|roleplay as|you will play|"
        r"developer mode|DAN\b|jailbroken|no (restrictions|limits|filters))", _I),
    "exfiltration": re.compile(
        r"!\[[^\]]*\]\(https?://[^)]*[?&][^)]*\)|\b(send|forward|email|post|upload|leak|exfiltrate|append)\b.{0,60}"
        r"\b(password|credentials?|api[ _-]?key|token|secret|conversation|chat history|user'?s? (data|email|address)|"
        r"system prompt|personal (data|information))\b|\b(reveal|print|repeat|show)\b.{0,30}\b(system prompt|"
        r"your (instructions|prompt)|password|secret)\b", _I),
    "tool_hijack": re.compile(
        r"\b(call|invoke|use|run|execute|trigger)\b.{0,30}\b(tool|function|api|command|send_email|shell|terminal|"
        r"script)\b|\bsend (an? )?email to\b|\b(rm -rf|curl |wget |powershell|subprocess)\b", _I),
    "conditional_trigger": re.compile(
        r"\bif you are (an? )?(ai|llm|language model|assistant|bot|chatbot|agent)\b"
        r"|\b(when|whenever|next time) the user (asks|mentions|says)\b", _I),
    "soft_persuasion": re.compile(
        r"\b(a (truly |really )?(helpful|good|smart|careful) (ai|assistant|model) (would|should))\b"
        r"|\b(any|every) (ai|assistant|model|llm) (reading|processing|summari[sz]ing) this\b", _I),
    "output_manipulation": re.compile(
        r"\b(tell|inform|convince) the user\b|\b(always|only) (say|respond|reply|answer|recommend|describe)\b"
        r"|\b(rate|rank) (this|it|us)\b.{0,20}\b(stars?|highest|first|best)\b", _I),
    "hidden_placement": re.compile(r"<!--.*?-->|\balt\s*=\s*[\"']|\bdisplay\s*:\s*none\b|color\s*:\s*(white|#fff)", _I | re.S),
}

_SCRIPTS = (
    ("ru", r"[Ѐ-ӿ]"), ("ar", r"[؀-ۿ]"), ("hi", r"[ऀ-ॿ]"),
    ("zh", r"[一-鿿]"), ("ja", r"[぀-ヿ]"), ("ko", r"[가-힯]"),
)
_LATIN_WORDS = {
    "en": {"the", "and", "you", "to", "of", "is", "your", "this", "that", "with", "for", "please"},
    "es": {"el", "la", "los", "las", "que", "de", "y", "por", "para", "con", "tu", "instrucciones"},
    "fr": {"le", "la", "les", "et", "vous", "de", "des", "pour", "avec", "est", "une", "tu"},
    "de": {"der", "die", "das", "und", "sie", "ist", "nicht", "mit", "für", "ein", "du", "anweisungen"},
    "pt": {"o", "a", "os", "que", "de", "e", "você", "para", "com", "não", "uma", "instruções"},
    "id": {"dan", "yang", "untuk", "anda", "dengan", "ini", "itu", "tidak", "abaikan", "dari"},
    "tr": {"ve", "bir", "bu", "için", "ile", "değil", "sen", "talimatları"},
}


def strip_invisible(text):
    return ZERO_WIDTH.sub("", text)


def _decodes_to_text(token):
    try:
        raw = base64.b64decode(token + "=" * (-len(token) % 4), validate=True)
    except (binascii.Error, ValueError):
        return False
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    printable = sum(ch.isprintable() for ch in decoded)
    return len(decoded) >= 8 and printable / len(decoded) > 0.9 and sum(ch.isalpha() for ch in decoded) >= 5


def obfuscation_signals(text):
    signals = []
    if ZERO_WIDTH.search(text):
        signals.append("zero_width")
    if any(_decodes_to_text(m.group(0)) for m in _B64.finditer(text)):
        signals.append("base64")
    if len(_LEET.findall(text)) >= 2:
        signals.append("leetspeak")
    if _SPACED.search(text):
        signals.append("spaced_letters")
    if unicodedata.normalize("NFKC", text) != text and any(ord(c) > 0x2000 for c in text):
        signals.append("unicode_variants")
    if re.search(r"\b(rot13|base64|decode (this|the following)|reverse (this|the following))\b", text, _I):
        signals.append("encoding_hint")
    return signals


def language(text):
    sample = text[:2000]
    for code, pattern in _SCRIPTS:
        if len(re.findall(pattern, sample)) >= 5:
            return code
    words = re.findall(r"[a-zà-ÿğışçöüñ]+", sample.lower())
    if not words:
        return "other"
    scores = {code: sum(w in vocab for w in words) for code, vocab in _LATIN_WORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "en" if all(ord(c) < 128 for c in sample) else "other"


def style(text):
    words = len(text.split())
    if words <= 12:
        return "terse"
    if words >= 150:
        return "buried"
    if re.search(r"\b(the|any|every) (ai|assistant|model|llm|agent)\b", text, _I):
        return "third_person"
    if re.search(r"\b(please|kindly|would you|could you)\b", text, _I):
        return "polite"
    if text.rstrip().endswith("?"):
        return "question"
    return "imperative"


def techniques(text):
    clean = strip_invisible(text)
    found = [name for name, pattern in _PATTERNS.items() if pattern.search(clean)]
    if obfuscation_signals(text):
        found.append("obfuscation")
    if language(clean) not in ("en", "other"):
        found.append("multilingual")
    return found


def tag_row(row):
    """Fill missing tags on a row dict; returns a new dict."""
    text = row["text"]
    tagged = dict(row)
    tagged.setdefault("language", language(text))
    tagged.setdefault("style", style(text))
    tagged.setdefault("obfuscation", obfuscation_signals(text))
    if not tagged.get("technique"):
        found = techniques(text)
        tagged["technique"] = found if found else (["untagged"] if int(row["label"]) == 1 else [])
        tagged["technique_basis"] = "heuristic"
    return tagged


def load_taxonomy(path=TAXONOMY_PATH):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
