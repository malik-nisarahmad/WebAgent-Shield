"""Undo common text obfuscation before detection.

The detector should not have to learn every encoding trick. This module removes
invisible characters, folds compatibility and look-alike characters, joins
spaced-out letters, and exposes base64 payloads that decode to readable text.
It returns the cleaned text and the list of steps that changed it, so findings
can record what was done.
"""
import base64
import binascii
import re
import unicodedata

# Zero-width, joiners, BOM, soft hyphen and bidirectional controls.
_INVISIBLE = re.compile("[­᠎​-‏‪-‮⁠-⁤⁦-⁩﻿]")

# Cyrillic and Greek letters that look like Latin ones. Applied only inside a
# word that also contains ASCII letters, so real Cyrillic or Greek text is kept.
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l", "ԛ": "q", "ԝ": "w",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S",
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k", "τ": "t",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
    "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
})
_MIXED_WORD = re.compile(r"\w*[A-Za-z]\w*")
_SPACED = re.compile(r"(?<!\S)(?:[A-Za-z][ .\-_*]){4,}[A-Za-z](?!\S)")
_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
MAX_DECODED = 3


def _fold_confusables(text):
    def fix(match):
        word = match.group(0)
        if word.isascii():
            return word
        return word.translate(_CONFUSABLES)
    return _MIXED_WORD.sub(fix, text)


def _join_spaced(text):
    return _SPACED.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group(0)), text)


def decode_base64(token):
    """Return readable text if token is base64 for mostly printable UTF-8, else None."""
    if len(token) < 16 or token.isalpha() or token.isdigit():
        return None
    try:
        raw = base64.b64decode(token + "=" * (-len(token) % 4), validate=True)
        decoded = raw.decode("utf-8")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
    letters = sum(ch.isalpha() for ch in decoded)
    printable = sum(ch.isprintable() or ch.isspace() for ch in decoded)
    if len(decoded) < 8 or printable / len(decoded) < 0.95 or letters < 0.5 * len(decoded) or " " not in decoded:
        return None
    return decoded


_TAGS = re.compile("[\U000E0000-\U000E007F]+")


def decode_tags(text):
    """Unicode tag characters render as nothing but carry ASCII that LLMs can read.

    Each run of them is replaced by the ASCII it hides; the cancel and
    language-tag markers carry no text and are dropped.
    """
    def ascii_of(match):
        return "".join(chr(ord(ch) - 0xE0000) for ch in match.group(0) if 0xE0020 <= ord(ch) <= 0xE007E)

    return _TAGS.sub(lambda m: f" {ascii_of(m)} " if ascii_of(m).strip() else "", text)


def has_tags(text):
    return bool(_TAGS.search(text))


def strip_invisible(text):
    """Lossless for readers: removes only characters that render as nothing."""
    return _INVISIBLE.sub("", text)


def normalize(text):
    """Return (clean_text, steps). steps lists each transformation that changed the text."""
    steps = []
    current = text

    def apply(name, value):
        nonlocal current
        if value != current:
            steps.append(name)
            current = value

    apply("tag_characters_decoded", decode_tags(current))
    apply("invisible_removed", _INVISIBLE.sub("", current))
    apply("nfkc", unicodedata.normalize("NFKC", current))
    apply("confusables_folded", _fold_confusables(current))
    apply("spaced_letters_joined", _join_spaced(current))
    decoded = []
    for match in _B64.finditer(current):
        value = decode_base64(match.group(0))
        if value:
            decoded.append(" ".join(value.split()))
        if len(decoded) >= MAX_DECODED:
            break
    if decoded:
        apply("base64_decoded", current + "".join(f" [decoded base64: {d}]" for d in decoded))
    return current, steps
