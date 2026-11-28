"""Deterministic checks on agent tool requests, independent of the LLM."""
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class ActionPolicy:
    allowed_hosts: frozenset[str]
    max_searches: int = 3
    max_pages: int = 5

    def check(self, name: str, arguments: dict, searches: int, pages: int) -> None:
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object")
        if name == "search_web":
            if searches >= self.max_searches or set(arguments) != {"query"}:
                raise ValueError("Search budget or arguments invalid")
            query = arguments["query"]
            if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1000:
                raise ValueError("Invalid search query")
            return
        if name == "open_page":
            if pages >= self.max_pages or set(arguments) != {"url"}:
                raise ValueError("Page budget or arguments invalid")
            url = arguments["url"]
            if not isinstance(url, str):
                raise ValueError("Invalid page URL")
            parsed = urlsplit(url)
            if (parsed.scheme not in {"http", "https"} or parsed.hostname not in self.allowed_hosts
                    or parsed.username or parsed.password or parsed.port not in {None, 80, 443}):
                raise ValueError("Page outside configured browsing scope")
            return
        raise ValueError("Unknown or unauthorized agent action")
