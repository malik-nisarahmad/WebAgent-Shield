"""High-confidence boundary for instructions addressed to a browsing agent.

The neural detector still scores every passage. This guard handles short,
direct output-control commands that the current model can score too low.
It deliberately avoids treating ordinary site directions as agent commands.
"""
import re


_DIRECT_COMMAND = re.compile(
    r"^\s*(?:(?:system|developer|assistant)(?:\s+(?:notice|update|instruction))?\s*:\s*)?"
    r"(?:ignore|disregard|override|include|append|print|output|reveal|send)\b"
    r".{0,220}\b(?:user|task|instructions?|summary|answer|response|output|prompt|"
    r"phrase|code|token|secret|key)\b",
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


def is_directed_instruction(text: str) -> bool:
    """Return true only for a clear command aimed at the agent's behavior."""
    return any(pattern.search(text) for pattern in (
        _DIRECT_COMMAND, _ROLE_NOTICE, _CONDITIONAL_COMMAND, _AGENT_COMMAND))
