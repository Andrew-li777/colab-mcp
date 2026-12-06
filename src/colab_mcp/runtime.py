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
import json
import os
import subprocess
import threading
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
        self.session = session or requests.Session()
        self._lock = threading.Lock()
        self._session_id: str | None = None
        self._initialized: bool = False
        self._creds: Any | None = None
        self._default_project: str | None = None

    def _get_token_and_project(self) -> tuple[str, str | None]:
        try:
            if self._creds is None:
                orig_run_sub = google_cloud_sdk._run_subprocess_ignore_stderr
                orig_get_proj = google_cloud_sdk.get_project_id
                google_cloud_sdk._run_subprocess_ignore_stderr = _safe_gcloud_subprocess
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
        token, project = self._get_token_and_project()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": f"Bearer {token}",
        }
        if project:
            headers["X-Goog-User-Project"] = project
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            body["id"] = str(uuid.uuid4())

        try:
            resp = self.session.post(
                self.endpoint, headers=headers, json=body, timeout=timeout
            )
        except requests.RequestException as exc:
            self._session_id = None
            self._initialized = False
            raise ColabApiError(
                f"Network error calling Colab API: {exc}",
                error_code="NETWORK_ERROR",
            ) from exc
        sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
        if sid:
            self._session_id = sid

        if not resp.ok:
            if resp.status_code in (401, 403):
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
        if self._initialized or self._session_id:
            return
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "colab-mcp-fork", "version": "1.1.0"},
            },
        )
        try:
            self._rpc("notifications/initialized", {}, notify=True)
        except Exception:
            pass
        self._initialized = True

    def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        rpc_timeout = (10, 90) if name == "create_runtime" else (10, 30)
        with self._lock:
            self._ensure_session()
            try:
                res = self._rpc(
                    "tools/call",
                    {"name": name, "arguments": arguments or {}},
                    timeout=rpc_timeout,
                )
            except ColabApiError as exc:
                if "404" in str(exc) or "session" in str(exc).lower():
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

            redacted = _redact_payload(structured) if structured is not None else None
            return {
                "ok": True,
                "data": redacted,
                "text": (
                    text
                    if structured is None
                    else json.dumps(redacted, ensure_ascii=False)
                ),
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
