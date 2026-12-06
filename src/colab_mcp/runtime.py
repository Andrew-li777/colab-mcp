# Copyright 2026 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Official Google Colab MCP API client for cloud runtime & GPU management."""

from __future__ import annotations

import asyncio
import base64
import contextlib
from datetime import datetime
import hashlib
import json
import os
from pathlib import PurePosixPath
import subprocess
import threading
import time
from typing import Any
import uuid
import warnings

from fastmcp import FastMCP
from fastmcp.tools.tool import ToolResult
import google.auth
from google.auth import _cloud_sdk as google_cloud_sdk
from google.auth.transport.requests import Request as GoogleAuthRequest
from mcp.types import TextContent
import requests

DEFAULT_COLAB_API_URL = "https://colaboratory.googleapis.com/mcp"
COLAB_API_URL_ENV = "COLAB_MCP_API_URL"
COLAB_QUOTA_PROJECT_ENV = "COLAB_MCP_QUOTA_PROJECT"
COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
REAUTH_CMD = (
    "gcloud auth application-default login --launch-browser "
    '--scopes="https://www.googleapis.com/auth/colaboratory,'
    "https://www.googleapis.com/auth/cloud-platform,"
    'openid,https://www.googleapis.com/auth/userinfo.email"'
)
HEADLESS_CHUNK_BYTES = 32 * 1024 * 1024
HEADLESS_DEFAULT_MAX_BYTES = 100 * 1024 * 1024
_PROXY_TOKEN_REFRESH_MARGIN_SECS = 120.0


class ColabApiError(RuntimeError):
    """Structured error from the official Colab remote MCP API."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "API_ERROR",
        remediation: str | None = None,
    ):
        super().__init__(message)
        self.error_code = error_code
        self.remediation = remediation

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error_code": self.error_code,
            "error": str(self),
        }
        if self.remediation:
            payload["remediation"] = self.remediation
        return payload


def _safe_gcloud_subprocess(command: tuple[str, ...] | list[str]) -> bytes:
    """Run gcloud without inheriting an open MCP stdio stdin pipe on Windows."""
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "timeout": 5,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.check_output(command, **kwargs)


def _redact_runtime(runtime: Any) -> Any:
    """Redact short-lived proxy tokens before returning runtime metadata."""
    if not isinstance(runtime, dict):
        return runtime
    copy = dict(runtime)
    conn = copy.get("connectionInfo")
    if isinstance(conn, dict):
        copy["connectionInfo"] = {
            "url": conn.get("url"),
            "expireTime": conn.get("expireTime"),
            "hasToken": bool(conn.get("token")),
        }
    return copy


def _redact_payload(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    out = dict(data)
    if "runtimes" in out and isinstance(out["runtimes"], list):
        out["runtimes"] = [_redact_runtime(rt) for rt in out["runtimes"]]
    if "runtime" in out and isinstance(out["runtime"], dict):
        out["runtime"] = _redact_runtime(out["runtime"])
    if "connectionInfo" in out:
        return _redact_runtime(out)
    return out


def _classify_http_error(status: int, body: str) -> ColabApiError:
    lowered = body.lower()
    if (
        "insufficient" in lowered
        and "scope" in lowered
        or "access_token_scope_insufficient" in lowered
    ):
        return ColabApiError(
            f"HTTP {status}: ADC credentials lack the '{COLAB_SCOPE}' scope.",
            error_code="AUTH_SCOPE_REQUIRED",
            remediation=REAUTH_CMD,
        )
    if "service_disabled" in lowered or "has not been used in project" in lowered:
        return ColabApiError(
            f"HTTP {status}: colaboratory.googleapis.com is not enabled on the quota project.",
            error_code="API_NOT_ENABLED",
            remediation="Enable colaboratory.googleapis.com on your Google Cloud project.",
        )
    if status in (401, 403):
        return ColabApiError(
            f"HTTP {status}: Google Colab API authorization failed ({body[:300]}).",
            error_code="AUTH_ERROR",
            remediation=REAUTH_CMD,
        )
    if status in (412, 429) or "failed_precondition" in lowered or "resource_exhausted" in lowered:
        return ColabApiError(
            f"HTTP {status}: Colab runtime capacity or quota limit reached ({body[:300]}).",
            error_code="QUOTA_OR_PRECONDITION",
        )
    return ColabApiError(
        f"HTTP {status}: {body[:400]}",
        error_code="API_ERROR",
    )


def _parse_mcp_response(text: str) -> dict[str, Any]:
    stripped = text.lstrip()
    if stripped.startswith("event:") or "\ndata:" in text:
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == "[DONE]":
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and (
                "result" in parsed or "error" in parsed
            ):
                return parsed
        raise ColabApiError("Empty SSE response from Colab MCP endpoint.")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ColabApiError("Unexpected non-object JSON response from Colab MCP.")
    return parsed


_VARIANT_RANK = {"VARIANT_GPU": 0, "VARIANT_TPU": 1, "VARIANT_CPU": 2}
_ACCEL_RANK = {
    "H100": 0,
    "G4": 1,
    "A100": 2,
    "L4": 3,
    "T4": 4,
    "V6E1": 5,
    "V5E1": 6,
    "NONE": 99,
}
_SHAPE_RANK = {"SHAPE_HIGHMEM": 0, "SHAPE_STANDARD": 1}


def _runtime_spec_sort_key(item: Any) -> tuple[int, int, int, str]:
    if not isinstance(item, dict):
        return (9, 999, 9, "")
    key = item.get("key") or item.get("runtimeSpec") or {}
    variant = str(key.get("variant") or "").upper()
    acc = str(key.get("accelerator") or "").upper()
    shape = str(key.get("shape") or "").upper()
    return (
        _VARIANT_RANK.get(variant, 8),
        _ACCEL_RANK.get(acc, 50),
        _SHAPE_RANK.get(shape, 5),
        acc,
    )


def _normalize_runtime_name(name: str) -> str:
    cleaned = (name or "").strip()
    if not cleaned:
        raise ColabApiError("runtime name must not be empty.", error_code="INVALID_INPUT")
    return cleaned if cleaned.startswith("runtimes/") else f"runtimes/{cleaned}"


def _normalize_session_name(session_name: str, runtime_name: str | None = None) -> str:
    cleaned = (session_name or "").strip()
    if not cleaned:
        raise ColabApiError("session_name must not be empty.", error_code="INVALID_INPUT")
    if cleaned.startswith("runtimes/") and "/sessions/" in cleaned:
        return cleaned
    if not runtime_name or not runtime_name.strip():
        raise ColabApiError(
            "Provide full session name (runtimes/{id}/sessions/{sid}) or specify runtime_name.",
            error_code="INVALID_INPUT",
        )
    return f"{_normalize_runtime_name(runtime_name)}/sessions/{cleaned}"


def _parse_rfc3339(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _to_jupyter_rel_path(remote_path: str) -> str:
    return (remote_path or "").strip().lstrip("/")


def _normalize_runtime_spec(
    accelerator: str,
    variant: str,
    shape: str,
) -> dict[str, str]:
    acc = (accelerator or "T4").strip().upper()
    shp = (shape or "SHAPE_STANDARD").strip().upper()
    if shp in ("STANDARD", "SHAPE_STANDARD"):
        shp = "SHAPE_STANDARD"
    elif shp in ("HIGHMEM", "HIGH_RAM", "SHAPE_HIGHMEM"):
        shp = "SHAPE_HIGHMEM"

    if acc in ("NONE", "CPU"):
        return {
            "variant": "VARIANT_CPU",
            "accelerator": "NONE",
            "shape": shp,
        }
    var = (variant or "VARIANT_GPU").strip().upper()
    if var in ("CPU", "VARIANT_CPU"):
        var = "VARIANT_CPU"
    elif var in ("GPU", "VARIANT_GPU"):
        var = "VARIANT_GPU"
    elif var in ("TPU", "VARIANT_TPU"):
        var = "VARIANT_TPU"
    if (
        acc in ("V5E1", "V6E1", "V2_8", "V2-8", "V5E_1", "V6E_1")
        or acc.startswith(("V2", "V3", "V4", "V5", "V6", "TPU"))
    ) and var == "VARIANT_GPU":
        var = "VARIANT_TPU"
    return {
        "variant": var,
        "accelerator": acc,
        "shape": shp,
    }


class ColabApiClient:
    """Streamable HTTP MCP client for https://colaboratory.googleapis.com/mcp."""

    def __init__(
        self,
        endpoint: str | None = None,
        quota_project: str | None = None,
        session: requests.Session | None = None,
    ):
        self.endpoint = (
            endpoint or os.environ.get(COLAB_API_URL_ENV) or DEFAULT_COLAB_API_URL
        )
        self.quota_project = quota_project or os.environ.get(COLAB_QUOTA_PROJECT_ENV)
        self._custom_session = session
        self.session = session or requests.Session()
        self._thread_local = threading.local()
        self._lock = threading.RLock()
        self._session_id: str | None = None
        self._initialized: bool = False
        self._creds: Any | None = None
        self._default_project: str | None = None
        self._runtime_conn_cache: dict[str, dict[str, Any]] = {}

    def _get_http_session(self) -> requests.Session:
        if self._custom_session is not None:
            return self._custom_session
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._thread_local.session = sess
        return sess

    def _get_token_and_project(self) -> tuple[str, str | None]:
        with self._lock:
            try:
                if self._creds is None:
                    orig_run_sub = google_cloud_sdk._run_subprocess_ignore_stderr
                    orig_get_proj = google_cloud_sdk.get_project_id
                    google_cloud_sdk._run_subprocess_ignore_stderr = (
                        _safe_gcloud_subprocess
                    )
                    if self.quota_project:
                        google_cloud_sdk.get_project_id = lambda: self.quota_project
                    try:
                        with warnings.catch_warnings():
                            if self.quota_project:
                                warnings.filterwarnings(
                                    "ignore",
                                    message=".*without a quota project.*",
                                    category=UserWarning,
                                )
                            if self.quota_project:
                                creds, default_project = google.auth.default(
                                    quota_project_id=self.quota_project
                                )
                            else:
                                creds, default_project = google.auth.default()
                    finally:
                        google_cloud_sdk._run_subprocess_ignore_stderr = orig_run_sub
                        google_cloud_sdk.get_project_id = orig_get_proj
                    if getattr(creds, "requires_scopes", False):
                        creds = creds.with_scopes([COLAB_SCOPE])
                    self._creds = creds
                    self._default_project = default_project
                if not getattr(self._creds, "valid", False) or not getattr(
                    self._creds, "token", None
                ):
                    self._creds.refresh(GoogleAuthRequest())
            except Exception as exc:
                self._creds = None
                raise ColabApiError(
                    f"Failed to obtain Google ADC credentials: {exc}",
                    error_code="AUTH_ERROR",
                    remediation=REAUTH_CMD,
                ) from exc

            token = getattr(self._creds, "token", None)
            if not token:
                self._creds = None
                raise ColabApiError(
                    "Obtained empty ADC access token.",
                    error_code="AUTH_ERROR",
                    remediation=REAUTH_CMD,
                )
            project = (
                self.quota_project
                or getattr(self._creds, "quota_project_id", None)
                or self._default_project
            )
            return token, project

    def _rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        notify: bool = False,
        timeout: int | float | tuple[int, int] = (10, 45),
    ) -> dict[str, Any] | None:
        with self._lock:
            token, project = self._get_token_and_project()
            sid_header = self._session_id
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": f"Bearer {token}",
        }
        if project:
            headers["X-Goog-User-Project"] = project
        if sid_header:
            headers["Mcp-Session-Id"] = sid_header

        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            body["id"] = str(uuid.uuid4())

        http_sess = self._get_http_session()
        try:
            resp = http_sess.post(
                self.endpoint, headers=headers, json=body, timeout=timeout
            )
        except requests.RequestException as exc:
            with self._lock:
                self._session_id = None
                self._initialized = False
            raise ColabApiError(
                f"Network error calling Colab API: {exc}",
                error_code="NETWORK_ERROR",
            ) from exc
        sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
        if sid:
            with self._lock:
                self._session_id = sid

        if not resp.ok:
            if resp.status_code in (401, 403):
                with self._lock:
                    self._creds = None
            raise _classify_http_error(resp.status_code, resp.text)

        if notify:
            return None

        parsed = _parse_mcp_response(resp.text)
        if "error" in parsed and parsed["error"] is not None:
            err = parsed["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            lowered = msg.lower()
            if "scope" in lowered or "unauthenticated" in lowered:
                raise ColabApiError(
                    msg, error_code="AUTH_SCOPE_REQUIRED", remediation=REAUTH_CMD
                )
            if "failed_precondition" in lowered or "resource_exhausted" in lowered:
                raise ColabApiError(msg, error_code="QUOTA_OR_PRECONDITION")
            raise ColabApiError(msg, error_code="API_ERROR")
        return parsed.get("result")

    def _ensure_session(self) -> None:
        with self._lock:
            if self._initialized or self._session_id:
                return
            self._rpc(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "colab-mcp-fork", "version": "1.2.0"},
                },
            )
            try:
                self._rpc("notifications/initialized", {}, notify=True)
            except Exception:
                pass
            self._initialized = True

    def _cache_runtime_entry(self, rt_obj: Any) -> None:
        if not isinstance(rt_obj, dict):
            return
        rt_name = rt_obj.get("name")
        conn = rt_obj.get("connectionInfo")
        if not isinstance(rt_name, str) or not isinstance(conn, dict):
            return
        url = conn.get("url")
        token = conn.get("token")
        if url and token:
            with self._lock:
                self._runtime_conn_cache[rt_name] = {
                    "url": str(url).rstrip("/"),
                    "token": str(token),
                    "expires_at": _parse_rfc3339(conn.get("expireTime")),
                }

    def _cache_connection_from_raw(self, raw_data: Any) -> None:
        if not isinstance(raw_data, dict):
            return
        if "name" in raw_data and "connectionInfo" in raw_data:
            self._cache_runtime_entry(raw_data)
        if isinstance(raw_data.get("runtime"), dict):
            self._cache_runtime_entry(raw_data["runtime"])
        if isinstance(raw_data.get("runtimes"), list):
            for item in raw_data["runtimes"]:
                self._cache_runtime_entry(item)

    def _evict_runtime_connection(self, runtime_name: str) -> None:
        with self._lock:
            self._runtime_conn_cache.pop(runtime_name, None)

    def call_tool_raw(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: tuple[int, int] | None = None,
    ) -> tuple[dict[str, Any], Any]:
        rpc_timeout = timeout or ((10, 90) if name == "create_runtime" else (10, 30))
        lock_ctx = self._lock if self._custom_session is not None else contextlib.nullcontext()
        with lock_ctx:
            self._ensure_session()
            try:
                res = self._rpc(
                    "tools/call",
                    {"name": name, "arguments": arguments or {}},
                    timeout=rpc_timeout,
                )
            except ColabApiError as exc:
                if "404" in str(exc) or "session" in str(exc).lower():
                    with self._lock:
                        self._session_id = None
                        self._initialized = False
                    self._ensure_session()
                    res = self._rpc(
                        "tools/call",
                        {"name": name, "arguments": arguments or {}},
                        timeout=rpc_timeout,
                    )
                else:
                    raise

            result = res or {}
            content = result.get("content") or []
            text = "\n".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ).strip()
            structured = result.get("structuredContent")
            if structured is None and text:
                try:
                    structured = json.loads(text)
                except json.JSONDecodeError:
                    structured = None
            if result.get("isError"):
                lowered = text.lower()
                code = (
                    "QUOTA_OR_PRECONDITION"
                    if "failed_precondition" in lowered or "resource_exhausted" in lowered
                    else "API_ERROR"
                )
                raise ColabApiError(
                    text or f"Colab API tool {name} failed.", error_code=code
                )

            self._cache_connection_from_raw(structured)
            if name == "delete_runtime" and isinstance(arguments, dict) and arguments.get("name"):
                self._evict_runtime_connection(str(arguments["name"]))

            redacted = _redact_payload(structured) if structured is not None else None
            payload = {
                "ok": True,
                "data": redacted,
                "text": (
                    text
                    if structured is None
                    else json.dumps(redacted, ensure_ascii=False)
                ),
            }
            return payload, structured

    def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        payload, _ = self.call_tool_raw(name, arguments)
        return payload

    def get_runtime_connection(
        self, runtime_name: str, *, force_refresh: bool = False
    ) -> tuple[str, str]:
        rt_name = _normalize_runtime_name(runtime_name)
        with self._lock:
            cached = self._runtime_conn_cache.get(rt_name)
        if cached and not force_refresh:
            exp = cached.get("expires_at")
            if exp is None or (exp - time.time()) > _PROXY_TOKEN_REFRESH_MARGIN_SECS:
                return str(cached["url"]), str(cached["token"])

        self.call_tool_raw("get_runtime", {"name": rt_name})
        with self._lock:
            refreshed = self._runtime_conn_cache.get(rt_name)
        if not refreshed or not refreshed.get("url") or not refreshed.get("token"):
            raise ColabApiError(
                f"Runtime '{rt_name}' did not return active connectionInfo.",
                error_code="CONNECTION_UNAVAILABLE",
            )
        return str(refreshed["url"]), str(refreshed["token"])

    def _jupyter_request(
        self,
        runtime_name: str,
        method: str,
        rel_endpoint: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
        stream: bool = False,
        retry_on_404: bool = True,
        timeout: tuple[int, int] = (10, 120),
    ) -> requests.Response:
        url, token = self.get_runtime_connection(runtime_name)
        http_sess = self._get_http_session()
        target = f"{url.rstrip('/')}/{rel_endpoint.lstrip('/')}"
        try:
            resp = http_sess.request(
                method,
                target,
                headers={"X-Colab-Runtime-Proxy-Token": token},
                json=json_body,
                params=params,
                stream=stream,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise ColabApiError(
                f"Runtime HTTP error contacting Jupyter server: {exc}",
                error_code="NETWORK_ERROR",
            ) from exc

        if resp.status_code == 404 and retry_on_404:
            resp.close()
            url, token = self.get_runtime_connection(runtime_name, force_refresh=True)
            target = f"{url.rstrip('/')}/{rel_endpoint.lstrip('/')}"
            try:
                resp = http_sess.request(
                    method,
                    target,
                    headers={"X-Colab-Runtime-Proxy-Token": token},
                    json=json_body,
                    params=params,
                    stream=stream,
                    timeout=timeout,
                )
            except requests.RequestException as exc:
                raise ColabApiError(
                    f"Runtime HTTP retry failed: {exc}",
                    error_code="NETWORK_ERROR",
                ) from exc
        return resp

    def runtime_list_files(
        self, runtime_name: str, remote_dir: str = "/content"
    ) -> list[dict[str, Any]]:
        rel_dir = _to_jupyter_rel_path(remote_dir)
        resp = self._jupyter_request(
            runtime_name,
            "GET",
            f"api/contents/{rel_dir}",
            params={"content": "1"},
        )
        if resp.status_code == 404:
            raise ColabApiError(
                f"Remote directory not found: {remote_dir}",
                error_code="NOT_FOUND",
            )
        if not resp.ok:
            raise _classify_http_error(resp.status_code, resp.text)
        data = resp.json()
        if isinstance(data, dict) and data.get("type") == "directory":
            entries = data.get("content") or []
            out: list[dict[str, Any]] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                entry_path = "/" + str(entry.get("path") or "").lstrip("/")
                out.append(
                    {
                        "name": entry.get("name", ""),
                        "path": entry_path,
                        "type": entry.get("type", "file"),
                        "size": entry.get("size"),
                        "last_modified": entry.get("last_modified"),
                    }
                )
            out.sort(key=lambda item: (0 if item["type"] == "directory" else 1, str(item["name"])))
            return out
        if isinstance(data, dict):
            return [
                {
                    "name": data.get("name", PurePosixPath(remote_dir).name if remote_dir else ""),
                    "path": "/" + str(data.get("path") or rel_dir).lstrip("/"),
                    "type": data.get("type", "file"),
                    "size": data.get("size"),
                    "last_modified": data.get("last_modified"),
                }
            ]
        return []

    def runtime_upload_bytes(
        self,
        runtime_name: str,
        remote_path: str,
        data: bytes,
        *,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        rel_path = _to_jupyter_rel_path(remote_path)
        if not overwrite:
            probe = self._jupyter_request(
                runtime_name,
                "GET",
                f"api/contents/{rel_path}",
                params={"content": "0"},
                retry_on_404=False,
            )
            if probe.ok:
                raise ColabApiError(
                    f"Remote file already exists: {remote_path}",
                    error_code="FILE_EXISTS",
                )

        parts = PurePosixPath(rel_path).parts
        # Ensure parent subdirectories under /content exist level by level.
        for idx in range(2, len(parts)):
            parent_rel = "/".join(parts[:idx])
            dir_resp = self._jupyter_request(
                runtime_name,
                "PUT",
                f"api/contents/{parent_rel}",
                json_body={"type": "directory"},
            )
            if not dir_resp.ok and dir_resp.status_code != 409:
                raise _classify_http_error(dir_resp.status_code, dir_resp.text)

        total = len(data)
        if total <= HEADLESS_CHUNK_BYTES:
            body = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(data).decode("ascii"),
            }
            put_resp = self._jupyter_request(
                runtime_name, "PUT", f"api/contents/{rel_path}", json_body=body
            )
            if not put_resp.ok:
                raise _classify_http_error(put_resp.status_code, put_resp.text)
        else:
            chunks = [
                data[pos : pos + HEADLESS_CHUNK_BYTES]
                for pos in range(0, total, HEADLESS_CHUNK_BYTES)
            ]
            last_idx = len(chunks) - 1
            for idx, piece in enumerate(chunks):
                chunk_num = -1 if idx == last_idx else idx + 1
                body = {
                    "type": "file",
                    "format": "base64",
                    "content": base64.b64encode(piece).decode("ascii"),
                    "chunk": chunk_num,
                }
                put_resp = self._jupyter_request(
                    runtime_name, "PUT", f"api/contents/{rel_path}", json_body=body
                )
                if not put_resp.ok:
                    raise _classify_http_error(put_resp.status_code, put_resp.text)

        return {
            "size": total,
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    def runtime_download_bytes(
        self,
        runtime_name: str,
        remote_path: str,
        *,
        max_bytes: int = HEADLESS_DEFAULT_MAX_BYTES,
    ) -> bytes:
        rel_path = _to_jupyter_rel_path(remote_path)
        resp = self._jupyter_request(
            runtime_name,
            "GET",
            f"files/{rel_path}",
            stream=True,
        )
        try:
            if resp.status_code == 404:
                raise ColabApiError(
                    f"Remote file not found: {remote_path}",
                    error_code="NOT_FOUND",
                )
            if not resp.ok:
                raise _classify_http_error(resp.status_code, resp.text)

            buf = bytearray()
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                if len(buf) + len(chunk) > max_bytes:
                    raise ColabApiError(
                        f"Remote file exceeds max_bytes limit ({max_bytes} bytes).",
                        error_code="FILE_TOO_LARGE",
                    )
                buf.extend(chunk)
            return bytes(buf)
        finally:
            resp.close()

    def execute_runtime_code(
        self,
        code: str,
        *,
        runtime_name: str | None = None,
        session_name: str | None = None,
        execution_id: str | None = None,
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        if not code or not code.strip():
            raise ColabApiError("code must not be empty.", error_code="INVALID_INPUT")
        rt_clean = (runtime_name or "").strip()
        sess_clean = (session_name or "").strip()
        if rt_clean and sess_clean:
            if sess_clean.startswith("runtimes/") and "/sessions/" in sess_clean:
                raise ColabApiError(
                    "Specify either runtime_name or session_name, not both.",
                    error_code="INVALID_INPUT",
                )
            # Short session ID paired with runtime_name -> normalized full session path
            sess_clean = _normalize_session_name(sess_clean, rt_clean)
            rt_clean = ""

        if not rt_clean and not sess_clean:
            raise ColabApiError(
                "Provide runtime_name or session_name.",
                error_code="INVALID_INPUT",
            )

        args: dict[str, Any] = {"code": code}
        exec_id_used: str | None = None
        if sess_clean:
            args["session"] = sess_clean
            exec_id_used = (execution_id or "").strip() or str(uuid.uuid4())
            args["executionId"] = exec_id_used
        else:
            args["runtime"] = _normalize_runtime_name(rt_clean)

        clamped = max(10, min(int(timeout_seconds), 600))
        payload, raw = self.call_tool_raw(
            "execute_code", args, timeout=(10, clamped + 15)
        )
        data = raw if isinstance(raw, dict) else (payload.get("data") or {})
        if not isinstance(data, dict):
            data = {}

        stdout = str(data.get("stdout") or "")
        stderr = str(data.get("stderr") or "")
        result_val = data.get("result")
        exec_err = data.get("executionError")
        out_sess = data.get("session") or args.get("session")
        truncated = bool(data.get("outputTruncated"))

        parts: list[str] = []
        if stdout:
            parts.append(stdout.rstrip())
        if stderr:
            parts.append(f"[stderr]\n{stderr.rstrip()}")
        if result_val is not None and result_val != "":
            parts.append(f"[result] {result_val}")
        if exec_err:
            parts.append(f"[error] {json.dumps(exec_err, ensure_ascii=False)}")
        summary_text = "\n".join(parts).strip() or payload.get("text") or "Executed."

        return {
            "ok": not bool(exec_err),
            "session": out_sess,
            "execution_id": exec_id_used,
            "stdout": stdout,
            "stderr": stderr,
            "result": result_val,
            "execution_error": exec_err,
            "output_truncated": truncated,
            "text": summary_text,
        }


def _result(payload: dict[str, Any], message: str) -> ToolResult:
    return ToolResult(
        content=[TextContent(type="text", text=message)],
        structured_content=payload,
    )


def register_runtime_tools(
    mcp: FastMCP, api_client: ColabApiClient | None = None
) -> None:
    """Register official Colab runtime & GPU management tools."""
    if getattr(mcp, "_colab_runtime_registered", False):
        return
    setattr(mcp, "_colab_runtime_registered", True)

    client = api_client or ColabApiClient()

    @mcp.tool(
        name="get_colab_subscription",
        description="Get the current Google Colab subscription tier (free, Pro, or Pro+).",
    )
    async def get_colab_subscription() -> ToolResult:
        try:
            res = await asyncio.to_thread(client.call_tool, "get_subscription", {})
            return _result(res, res["text"] or "Fetched subscription tier.")
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))

    @mcp.tool(
        name="list_colab_runtime_specs",
        description=(
            "List available Colab runtime specs (H100, G4, A100, L4, T4, TPU, CPU) sorted "
            "by hardware tier and whether the current account is eligible for each."
        ),
    )
    async def list_colab_runtime_specs() -> ToolResult:
        try:
            res = await asyncio.to_thread(client.call_tool, "list_runtime_specs", {})
            data = res.get("data")
            if isinstance(data, dict) and isinstance(data.get("runtimeSpecs"), list):
                sorted_specs = sorted(
                    data["runtimeSpecs"], key=_runtime_spec_sort_key
                )
                updated_data = dict(data)
                updated_data["runtimeSpecs"] = sorted_specs
                res = dict(res)
                res["data"] = updated_data
                res["text"] = json.dumps(updated_data, ensure_ascii=False)
            return _result(res, res["text"] or "Fetched runtime specs.")
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))

    @mcp.tool(
        name="list_colab_runtimes",
        description="List currently allocated Colab cloud runtimes for this account.",
    )
    async def list_colab_runtimes() -> ToolResult:
        try:
            res = await asyncio.to_thread(client.call_tool, "list_runtimes", {})
            return _result(res, res["text"] or "Fetched active runtimes.")
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))

    @mcp.tool(
        name="create_colab_runtime",
        description=(
            "Create a Google Colab cloud runtime with the requested accelerator "
            "(e.g. T4, L4, G4, A100, V5E1, V6E1, or NONE/CPU) via the official Colab API."
        ),
    )
    async def create_colab_runtime(
        accelerator: str = "T4",
        variant: str = "VARIANT_GPU",
        shape: str = "SHAPE_STANDARD",
        runtime_id: str | None = None,
    ) -> ToolResult:
        spec = _normalize_runtime_spec(accelerator, variant, shape)
        args: dict[str, Any] = {
            "runtime": {"runtimeSpec": spec},
            "requestId": str(uuid.uuid4()),
        }
        if runtime_id and runtime_id.strip():
            args["runtimeId"] = runtime_id.strip()
        try:
            res = await asyncio.to_thread(client.call_tool, "create_runtime", args)
            return _result(res, res["text"] or "Created Colab runtime.")
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))

    @mcp.tool(
        name="delete_colab_runtime",
        description="Delete/release an allocated Colab runtime (format: runtimes/{runtime_id}).",
    )
    async def delete_colab_runtime(
        name: str,
        allow_missing: bool = True,
    ) -> ToolResult:
        cleaned = (name or "").strip()
        if not cleaned:
            err = {"ok": False, "error_code": "INVALID_INPUT", "error": "name must not be empty."}
            return _result(err, err["error"])
        runtime_name = cleaned if cleaned.startswith("runtimes/") else f"runtimes/{cleaned}"
        try:
            res = await asyncio.to_thread(
                client.call_tool,
                "delete_runtime",
                {"name": runtime_name, "allowMissing": bool(allow_missing)},
            )
            return _result(res, res["text"] or f"Deleted runtime {runtime_name}.")
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))

    @mcp.tool(
        name="get_colab_runtime",
        description="Get details for an allocated Colab cloud runtime (redacted; caches connectionInfo server-side).",
    )
    async def get_colab_runtime(name: str) -> ToolResult:
        try:
            runtime_name = _normalize_runtime_name(name)
            res = await asyncio.to_thread(
                client.call_tool, "get_runtime", {"name": runtime_name}
            )
            return _result(res, res["text"] or f"Fetched runtime {runtime_name}.")
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))

    @mcp.tool(
        name="create_colab_session",
        description=(
            "Create (or reuse) a stateful Jupyter kernel session on a Colab cloud runtime "
            "without needing a browser tab."
        ),
    )
    async def create_colab_session(
        runtime_name: str,
        session_id: str | None = None,
    ) -> ToolResult:
        try:
            parent = _normalize_runtime_name(runtime_name)
            args: dict[str, Any] = {"parent": parent}
            if session_id and session_id.strip():
                args["sessionId"] = session_id.strip()
            res = await asyncio.to_thread(client.call_tool, "create_session", args)
            return _result(res, res["text"] or f"Created session on {parent}.")
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))

    @mcp.tool(
        name="list_colab_sessions",
        description="List active headless Jupyter sessions on a Colab cloud runtime.",
    )
    async def list_colab_sessions(runtime_name: str) -> ToolResult:
        try:
            parent = _normalize_runtime_name(runtime_name)
            res = await asyncio.to_thread(
                client.call_tool, "list_sessions", {"parent": parent}
            )
            return _result(res, res["text"] or f"Listed sessions on {parent}.")
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))

    @mcp.tool(
        name="delete_colab_session",
        description="Close a headless Jupyter session on a Colab cloud runtime without deleting the GPU runtime.",
    )
    async def delete_colab_session(
        session_name: str,
        runtime_name: str | None = None,
    ) -> ToolResult:
        try:
            full_name = _normalize_session_name(session_name, runtime_name)
            res = await asyncio.to_thread(
                client.call_tool, "delete_session", {"name": full_name}
            )
            return _result(res, res["text"] or f"Deleted session {full_name}.")
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))

    @mcp.tool(
        name="execute_colab_code",
        description=(
            "Execute Python code directly on a Colab cloud runtime's Jupyter kernel without "
            "a browser tab. Pass either session_name (stateful, supports execution_id resume) "
            "or runtime_name (opens/uses a new stateful session)."
        ),
    )
    async def execute_colab_code(
        code: str,
        runtime_name: str | None = None,
        session_name: str | None = None,
        execution_id: str | None = None,
        timeout_seconds: int = 120,
    ) -> ToolResult:
        try:
            res = await asyncio.to_thread(
                client.execute_runtime_code,
                code,
                runtime_name=runtime_name,
                session_name=session_name,
                execution_id=execution_id,
                timeout_seconds=timeout_seconds,
            )
            return _result(res, res["text"])
        except ColabApiError as exc:
            return _result(exc.to_payload(), str(exc))
