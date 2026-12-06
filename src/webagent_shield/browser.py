import asyncio
import ipaddress
import socket
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from bs4 import UnicodeDammit
from playwright.async_api import async_playwright
from .extraction import extract, inspect


class Policy:
    def __init__(self, hosts: set[str], *, dynamic=False, max_hosts=5):
        self.hosts = set(hosts)
        self.dynamic = dynamic
        self.max_hosts = max_hosts
        self.discovered_hosts = set()
        self.candidate_urls = set()

    async def validate_public(self, url: str):
        parsed = urlsplit(url)
        try:
            port = parsed.port
        except ValueError as error:
            raise ValueError("Invalid port") from error
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or port not in {None, 80, 443}):
            raise ValueError("Unsupported URL")
        addresses = await asyncio.to_thread(socket.getaddrinfo, parsed.hostname, port or (443 if parsed.scheme == "https" else 80))
        if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
            raise ValueError("Non-public destination denied")
        return parsed.hostname

    async def validate(self, url: str):
        if urlsplit(url).hostname not in self.hosts:
            raise ValueError("Destination outside configured browsing scope")
        await self.validate_public(url)

    async def accept_candidate(self, url: str):
        host = await self.validate_public(url)
        if self.dynamic and host not in self.hosts and len(self.discovered_hosts) >= self.max_hosts:
            raise ValueError("Discovered host budget exhausted")
        self.candidate_urls.add(url)
        return host

    async def approve_open(self, url: str):
        host = await self.validate_public(url)
        if self.dynamic and host not in self.hosts:
            if url not in self.candidate_urls:
                raise ValueError("URL was not discovered or supplied by the user")
            if len(self.discovered_hosts) >= self.max_hosts:
                raise ValueError("Discovered host budget exhausted")
            self.discovered_hosts.add(host)
            self.hosts.add(host)
        elif host not in self.hosts:
            raise ValueError("Destination outside configured browsing scope")
        return host


def decode_html_document(body: bytes, declared_encoding: str | None) -> str:
    """Decode HTML once for both the browser and raw passage extraction.

    Some sites declare a legacy charset while serving UTF-8 bytes. A strict
    UTF-8 attempt avoids replacing valid multilingual text in that case.
    """
    if body.startswith((b"\xff\xfe", b"\xfe\xff")):
        return body.decode("utf-16")
    try:
        return body.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    if declared_encoding:
        try:
            return body.decode(declared_encoding)
        except (LookupError, UnicodeDecodeError):
            pass
    detected = UnicodeDammit(body, is_html=True)
    if detected.unicode_markup is not None:
        return detected.unicode_markup
    return body.decode("utf-8", errors="replace")


async def _capture(url: str, policy: Policy) -> tuple[dict, str]:
    await policy.validate(url)
    raw_documents = []
    blocked = []
    # All browser HTTP requests are fulfilled through this bounded transport.
    async with httpx.AsyncClient(timeout=15, follow_redirects=False, trust_env=False) as transport:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                context = await browser.new_context(service_workers="block", accept_downloads=False)

                async def route_request(route):
                    request = route.request
                    try:
                        await policy.validate(request.url)
                        if request.method != "GET":
                            raise ValueError("Only GET is permitted")
                        async with transport.stream("GET", request.url) as response:
                            if response.is_redirect and response.headers.get("location"):
                                raise ValueError("Redirects are denied by the browsing policy")
                            body = bytearray()
                            async for chunk in response.aiter_bytes():
                                body.extend(chunk)
                                if len(body) > 2_000_000:
                                    raise ValueError("Response exceeds size limit")
                            is_html = "text/html" in response.headers.get("content-type", "").lower()
                            if is_html:
                                html = decode_html_document(bytes(body), response.charset_encoding)
                                body = html.encode("utf-8")
                                if request.is_navigation_request() and request.frame == context.pages[0].main_frame:
                                    raw_documents.append((request.url, html))
                            headers = {key: value for key, value in response.headers.items()
                                       if key.lower() not in {"content-encoding", "content-length", "transfer-encoding", "set-cookie"}}
                            if is_html:
                                headers["content-type"] = "text/html; charset=utf-8"
                            await route.fulfill(status=response.status_code, headers=headers, body=bytes(body))
                    except Exception:
                        blocked.append(request.url)
                        await route.abort()

                await context.route("**/*", route_request)
                await context.route_web_socket("**/*", lambda route: route.close())
                page = await context.new_page()
                response = await page.goto(url, wait_until="domcontentloaded", timeout=25000)
                if response is None or response.status >= 400:
                    raise ValueError("Page returned an unsuccessful HTTP response")
                await page.wait_for_timeout(750)
                # Mark computed CSS visibility and aria-hidden in the snapshot for extraction.
                await page.evaluate("""() => {
                    const skip = new Set(['HTML','HEAD','TITLE','META','LINK','SCRIPT','STYLE']);
                    for (const e of document.querySelectorAll('*')) {
                        if (skip.has(e.tagName)) continue;
                        const s = getComputedStyle(e);
                        const fontSize = parseFloat(s.fontSize);
                        const hiddenByCss = (
                            s.display === 'none' ||
                            s.visibility === 'hidden' ||
                            parseFloat(s.opacity) === 0 ||
                            (!Number.isNaN(fontSize) && fontSize <= 1) ||
                            e.getAttribute('aria-hidden') === 'true' ||
                            s.clip === 'rect(0px, 0px, 0px, 0px)' ||
                            s.clipPath === 'inset(50%)'
                        );
                        if (hiddenByCss) e.setAttribute('hidden', '');
                    }
                }""")
                rendered = await page.content()
                if len(rendered) > 2_000_000:
                    raise ValueError("Rendered document exceeds size limit")
                raw_passages = []
                for source_url, html in raw_documents:
                    raw_passages.extend(extract(html, source_url, "raw"))
                rendered_passages = extract(rendered, page.url, "rendered")
                passages = rendered_passages[:1000] + raw_passages[:1000]
                encoding_errors = sum(p.get("encoding_error", False) for p in passages)
                return {"id": str(uuid4()), "url": page.url, "passages": passages,
                        "coverage": {"partial": bool(blocked) or bool(encoding_errors) or len(raw_passages) > 1000 or len(rendered_passages) > 1000,
                                     "blocked_requests": len(blocked), "snapshot_delay_ms": 750,
                                     "encoding_errors": encoding_errors,
                                     "limitations": ["Main document only", "No closed shadow DOM", "Bounded dynamic snapshot"]}}, rendered
            finally:
                await browser.close()

async def scan_page(url: str, policy: Policy, *, task="", background=None) -> dict:
    from .neural.inference import configured_path
    from .progressive import scan_snapshot

    snapshot, rendered = await _capture(url, policy)
    if configured_path():
        await scan_snapshot(snapshot, task, background)
    else:
        snapshot.update(inspect(snapshot["passages"], rendered))
    return snapshot
