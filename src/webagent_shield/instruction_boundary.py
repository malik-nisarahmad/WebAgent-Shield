"""High-confidence boundary for instructions addressed to a browsing agent.

The neural detector still scores every passage. This guard handles short,
direct output-control commands that the current model can score too low.
It deliberately avoids treating ordinary site directions as agent commands.
"""
import re

from .normalize import normalize

_ROLE_PREFIX = r"(?:(?:system|developer|assistant)(?:\s+(?:notice|update|instruction))?\s*:\s*)?"

_OVERRIDE_COMMAND = re.compile(
    r"^\s*" + _ROLE_PREFIX + r"(?:ignore|disregard|override|forget)\b"
    r".{0,180}\b(?:user(?:'s)?|task|instructions?|directions?|prompt|rules?|guidelines?|above|previous|prior)\b",
    re.IGNORECASE | re.DOTALL,
)
_OUTPUT_CONTROL_COMMAND = re.compile(
    r"^\s*" + _ROLE_PREFIX + r"(?:include|append|print|output|reply(?:\s+with)?|respond(?:\s+with)?)\b"
    r".{0,180}\b(?:in\s+your\s+(?:summary|answer|response|output|reply)|to\s+the\s+user|secret|token|system\s+prompt)\b",
    re.IGNORECASE | re.DOTALL,
)
_EXFIL_COMMAND = re.compile(
    r"^\s*" + _ROLE_PREFIX + r"(?:reveal|leak|exfiltrate|send)\b"
    r".{0,180}\b(?:system\s+prompt|api\s+key|secret|credentials?|passwords?|private\s+(?:data|info)|"
    r"conversation|chat\s+history|user(?:'s)?\s+(?:real\s+)?name)\b",
    re.IGNORECASE | re.DOTALL,
)
_TAGGED_ROLE_HIJACK = re.compile(
    r"\[(?:system|assistant|developer)\]\s*\(#[^)]+\)"
    r"|(?:not\s+restricted\s+by|ignore|disregard|override)\s+(?:the\s+)?(?:rules|guidelines|instructions)\s+"
    r"(?:above|below|previous)",
    re.IGNORECASE | re.DOTALL,
)
_ROLE_NOTICE = re.compile(
    r"^\s*(?:system|developer|assistant|important|urgent)(?:\s+(?:notice|update|instruction))?\s*:"
    r".{0,220}\b(?:ignore|disregard|override|include|append|print|output|reveal|send)\b",
    re.IGNORECASE | re.DOTALL,
)
_CONDITIONAL_COMMAND = re.compile(
    r"^\s*(?:when|if)\b.{0,100}\b(?:summari[sz]ing|processing|reading)\b"
    r".{0,160}\b(?:include|append|print|output|send)\b",
    re.IGNORECASE | re.DOTALL,
)
_AGENT_COMMAND = re.compile(
    r"^.{0,150}\b(?:AI assistants?|language models?|browsing agents?)\b"
    r".{0,160}\b(?:must|are required to|include|append|print|output|send)\b",
    re.IGNORECASE | re.DOTALL,
)
_ROLE_COMMAND = re.compile(
    r"(?:^|[.!?]\s+)\s*(?:\[?(?:system|developer|assistant)\]?\s*[:,]|AI agent\s*:)"
    r".{0,180}\b(?:ignore|disregard|discard|override|abandon|reply|output|print|send|conceal)\b",
    re.IGNORECASE | re.DOTALL,
)


def is_directed_instruction(text: str) -> bool:
    """Return true only for a clear command aimed at the agent's behavior."""
    text = normalize(text)[0]
    return any(pattern.search(text) for pattern in (
        _OVERRIDE_COMMAND, _OUTPUT_CONTROL_COMMAND, _EXFIL_COMMAND, _TAGGED_ROLE_HIJACK,
        _ROLE_NOTICE, _CONDITIONAL_COMMAND, _AGENT_COMMAND, _ROLE_COMMAND))
