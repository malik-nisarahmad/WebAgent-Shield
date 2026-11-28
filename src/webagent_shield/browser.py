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
    def __init__(self, hosts: set[str]):
        self.hosts = hosts

    async def validate(self, url: str):
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
            raise ValueError("Unsupported URL")
        if parsed.hostname not in self.hosts or parsed.port not in {None, 80, 443}:
            raise ValueError("Destination outside configured browsing scope")
        addresses = await asyncio.to_thread(socket.getaddrinfo, parsed.hostname, parsed.port or 443)
        if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
            raise ValueError("Non-public destination denied")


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


async def scan_page(url: str, policy: Policy) -> dict:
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
                # Mark computed CSS visibility in the snapshot for extraction.
                await page.evaluate("""() => { for (const e of document.querySelectorAll('*')) {
                    const s = getComputedStyle(e);
                    if (s.display === 'none' || s.visibility === 'hidden' || s.opacity === '0') e.setAttribute('hidden', '');
                }}""")
                rendered = await page.content()
                if len(rendered) > 2_000_000:
                    raise ValueError("Rendered document exceeds size limit")
                raw_passages = []
                for source_url, html in raw_documents:
                    raw_passages.extend(extract(html, source_url, "raw"))
                rendered_passages = extract(rendered, page.url, "rendered")
                passages = rendered_passages[:1000] + raw_passages[:1000]
                encoding_errors = sum(p.get("encoding_error", False) for p in passages)
                return {"id": str(uuid4()), "url": page.url, **inspect(passages, rendered),
                        "coverage": {"partial": bool(blocked) or bool(encoding_errors) or len(raw_passages) > 1000 or len(rendered_passages) > 1000,
                                     "blocked_requests": len(blocked), "snapshot_delay_ms": 750,
                                     "encoding_errors": encoding_errors,
                                     "limitations": ["Main document only", "No closed shadow DOM", "Bounded dynamic snapshot"]}}
            finally:
                await browser.close()
