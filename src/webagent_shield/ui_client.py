"""HTTP contract for presentation clients; independent of Streamlit and ML code."""
import os
from urllib.parse import urlparse

import httpx


class ShieldAPIError(RuntimeError):
    pass


class ShieldClient:
    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.getenv("SHIELD_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username:
            raise ValueError("SHIELD_API_URL must be an HTTP(S) address")

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            with httpx.Client(timeout=205, trust_env=False) as client:
                response = client.request(method, self.base_url + path, **kwargs)
                response.raise_for_status()
                return response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ShieldAPIError(f"Shield API request failed: {type(error).__name__}") from error

    def health(self) -> dict:
        return self._request("GET", "/health")

    def run(self, task: str, min_sources: int = 1, min_hosts: int = 1) -> dict:
        return self._request("POST", "/v1/agent-runs", json={
            "task": task, "min_sources": min_sources, "min_hosts": min_hosts})

    def get_run(self, run_id: str) -> dict:
        from uuid import UUID
        try:
            safe_id = str(UUID(run_id))
        except (ValueError, TypeError) as error:
            raise ShieldAPIError("Invalid run ID") from error
        return self._request("GET", f"/v1/agent-runs/{safe_id}")
