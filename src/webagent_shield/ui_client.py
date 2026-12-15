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

    def scan_file(self, name: str, data: bytes) -> dict:
        """Upload one file for scanning. A file the backend cannot read raises with its reason."""
        try:
            with httpx.Client(timeout=205, trust_env=False) as client:
                response = client.post(self.base_url + "/v1/file-scans", files={"file": (name, data)})
        except httpx.HTTPError as error:
            raise ShieldAPIError(f"Shield API request failed: {type(error).__name__}") from error
        if response.status_code in (413, 422):
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            raise ShieldAPIError(detail if isinstance(detail, str) else "The file could not be scanned")
        try:
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ShieldAPIError(f"Shield API request failed: {type(error).__name__}") from error

    def scan_repo(self, url: str, budget: int = 2000) -> dict:
        """Queue a GitHub repository scan; returns the job (id and status). A bad address raises its reason."""
        try:
            with httpx.Client(timeout=205, trust_env=False) as client:
                response = client.post(self.base_url + "/v1/repo-scans", json={"url": url, "budget": budget})
        except httpx.HTTPError as error:
            raise ShieldAPIError(f"Shield API request failed: {type(error).__name__}") from error
        if response.status_code == 422:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            raise ShieldAPIError(detail if isinstance(detail, str) else "Enter an https://github.com/owner/repo "
                                 "address and a budget between 100 and 5,000")
        try:
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ShieldAPIError(f"Shield API request failed: {type(error).__name__}") from error

    def get_repo_scan(self, scan_id: str) -> dict:
        from uuid import UUID
        try:
            safe_id = str(UUID(scan_id))
        except (ValueError, TypeError) as error:
            raise ShieldAPIError("Invalid scan ID") from error
        return self._request("GET", f"/v1/repo-scans/{safe_id}")

    def get_run(self, run_id: str) -> dict:
        from uuid import UUID
        try:
            safe_id = str(UUID(run_id))
        except (ValueError, TypeError) as error:
            raise ShieldAPIError("Invalid run ID") from error
        return self._request("GET", f"/v1/agent-runs/{safe_id}")
