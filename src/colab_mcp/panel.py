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

import json
import os
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from fastmcp.tools.tool import ToolResult
from mcp.types import TextContent

from colab_mcp.connection import build_connection_info
from colab_mcp.session import ColabSessionProxy

PANEL_RESOURCE_URI = "ui://colab/panel.html"
PANEL_UI_ENV_VAR = "COLAB_MCP_UI_HTML"
DEFAULT_PANEL_HTML_PATH = Path(__file__).parent / "ui" / "panel.html"
MAX_SOURCE_CHARS = 4000
MAX_OUTPUT_CHARS = 8000
MAX_CELLS_PREVIEW = 100

PANEL_TOOL_META = {
    "ui": {"resourceUri": PANEL_RESOURCE_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Colab"},
            {"type": "global", "title": "Colab"},
        ]
    },
}
APP_ONLY_META = {"ui": {"visibility": ["app"]}}


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n... [truncated {len(text) - limit} chars]"


def _join_lines(value: Any) -> str:
    if isinstance(value, list):
        return "".join(str(item) for item in value)
    if value is None:
        return ""
    return str(value)


def _extract_tool_text(result: Any) -> str:
    """Extract concatenated text content from a FastMCP Client call_tool result."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    content = getattr(result, "content", result)
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            text = getattr(block, "text", None)
            if text is not None:
                parts.append(str(text))
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        if parts:
            return "\n".join(parts)
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return str(result)


def _format_outputs(outputs: Any) -> str:
    """Convert Jupyter/Colab cell outputs into a compact readable string."""
    if not outputs:
        return ""
    if isinstance(outputs, str):
        return _truncate(outputs.rstrip(), MAX_OUTPUT_CHARS)
    if not isinstance(outputs, list):
        return _truncate(json.dumps(outputs, ensure_ascii=False), MAX_OUTPUT_CHARS)

    rendered: list[str] = []
    for item in outputs:
        if isinstance(item, str):
            rendered.append(item)
            continue
        if not isinstance(item, dict):
            rendered.append(str(item))
            continue

        output_type = item.get("output_type")
        if output_type == "stream":
            rendered.append(_join_lines(item.get("text")))
        elif output_type == "error":
            ename = item.get("ename", "Error")
            evalue = item.get("evalue", "")
            tb = _join_lines(item.get("traceback"))
            msg = f"{ename}: {evalue}".strip(": ")
            rendered.append(f"{msg}\n{tb}".strip() if tb else msg)
        elif "data" in item and isinstance(item["data"], dict):
            data = item["data"]
            if "text/plain" in data:
                rendered.append(_join_lines(data["text/plain"]))
            elif "text/html" in data:
                rendered.append("[HTML output]")
            elif any(k.startswith("image/") for k in data):
                rendered.append("[Image output]")
            else:
                rendered.append(json.dumps(data, ensure_ascii=False))
        elif "text" in item:
            rendered.append(_join_lines(item["text"]))
        else:
            rendered.append(json.dumps(item, ensure_ascii=False))

    combined = "\n".join(part for part in rendered if part).rstrip()
    return _truncate(combined, MAX_OUTPUT_CHARS)


def _parse_cells_payload(raw_text: str) -> tuple[int | None, list[dict[str, Any]]]:
    """Parse get_cells JSON response into (total_count, compact cell previews)."""
    if not raw_text.strip():
        return None, []
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return None, []

    if isinstance(parsed, dict):
        raw_cells = parsed.get("cells")
    elif isinstance(parsed, list):
        raw_cells = parsed
    else:
        return None, []

    if not isinstance(raw_cells, list):
        return None, []

    total_count = len(raw_cells)
    compact: list[dict[str, Any]] = []
    for idx, cell in enumerate(raw_cells[:MAX_CELLS_PREVIEW]):
        if not isinstance(cell, dict):
            continue
        source_text = _truncate(_join_lines(cell.get("source")), MAX_SOURCE_CHARS)
        raw_outputs = cell.get("outputs")
        output_preview = _format_outputs(raw_outputs)
        compact.append(
            {
                "index": idx,
                "id": str(cell.get("id", "")),
                "cell_type": str(cell.get("cell_type", "code")),
                "source": source_text,
                "has_outputs": bool(raw_outputs) or bool(output_preview),
                "output_preview": output_preview,
            }
        )
    return total_count, compact


def _extract_created_cell_id(raw_text: str) -> str | None:
    """Parse cell ID from add_code_cell response (JSON object or plain text)."""
    stripped = raw_text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            for key in ("cellId", "id", "cell_id"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        if isinstance(parsed, str) and parsed.strip():
            return parsed.strip()
    except json.JSONDecodeError:
        pass
    return stripped


def load_panel_html() -> str:
    """Load the bundled single-file MCP App HTML document."""
    override = os.environ.get(PANEL_UI_ENV_VAR)
    if override:
        override_path = Path(override)
        if override_path.is_file():
            return override_path.read_text(encoding="utf-8")
    if not DEFAULT_PANEL_HTML_PATH.is_file():
        raise FileNotFoundError(
            f"Colab MCP App HTML bundle not found at {DEFAULT_PANEL_HTML_PATH}"
        )
    return DEFAULT_PANEL_HTML_PATH.read_text(encoding="utf-8")


def _allowed_dirs_list() -> list[str]:
    raw = os.environ.get("COLAB_MCP_ALLOWED_DIRS", "")
    return [
        str(Path(item.strip()).expanduser().resolve())
        for item in raw.split(os.pathsep)
        if item.strip()
    ]


async def build_status_snapshot(
    session_mcp: ColabSessionProxy | None,
    *,
    include_cells: bool = False,
    include_outputs: bool = False,
    registry: Any | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Build a non-secret status snapshot for the Colab MCP connection."""
    allowed_dirs = _allowed_dirs_list()
    if registry is not None:
        slot = None
        slot_err: str | None = None
        try:
            slot = registry.resolve_slot(session_id)
        except Exception as exc:
            slot_err = str(exc)
        if slot is None:
            return {
                "status_code": 500,
                "status": "PROXY_DISABLED",
                "connected": False,
                "active_session_id": registry.active_session_id,
                "session_id": session_id or registry.active_session_id,
                "browser_sessions": registry.list_slots_summary(),
                "allowed_dirs": allowed_dirs,
                "ws_host": "127.0.0.1",
                "ws_port": None,
                "cell_count": None,
                "unlocked_tools": [],
                "cells": [],
                "warning": slot_err or "Browser session slot not found.",
            }
        wss = slot.wss
        proxy_client_wrapper = slot.proxy_client
        target_sid = slot.session_id
        active_sid = registry.active_session_id
        browser_sessions = registry.list_slots_summary()
    else:
        if (
            session_mcp is None
            or session_mcp.wss is None
            or session_mcp.proxy_client is None
        ):
            return {
                "status_code": 500,
                "status": "PROXY_DISABLED",
                "connected": False,
                "active_session_id": "default",
                "session_id": "default",
                "browser_sessions": [],
                "allowed_dirs": allowed_dirs,
                "ws_host": "127.0.0.1",
                "ws_port": None,
                "cell_count": None,
                "unlocked_tools": [],
                "cells": [],
                "warning": "Runtime proxy is disabled.",
            }
        wss = session_mcp.wss
        proxy_client_wrapper = session_mcp.proxy_client
        target_sid = "default"
        active_sid = "default"
        single_conn = bool(proxy_client_wrapper.is_connected())
        browser_sessions = [
            {
                "session_id": "default",
                "label": "Default Notebook",
                "notebook_url": "",
                "connected": single_conn,
                "status_code": 200 if single_conn else 503,
                "status": "CONNECTED" if single_conn else "DISCONNECTED",
                "ws_host": getattr(wss, "host", "127.0.0.1"),
                "ws_port": getattr(wss, "port", None),
                "is_active": True,
                "is_primary": True,
            }
        ]

    connected = bool(proxy_client_wrapper.is_connected())
    snapshot: dict[str, Any] = {
        "status_code": 200 if connected else 503,
        "status": "CONNECTED" if connected else "DISCONNECTED",
        "connected": connected,
        "session_id": target_sid,
        "active_session_id": active_sid,
        "browser_sessions": browser_sessions,
        "allowed_dirs": allowed_dirs,
        "ws_host": wss.host,
        "ws_port": wss.port,
        "cell_count": None,
        "unlocked_tools": [],
        "cells": [],
    }

    if not connected:
        return snapshot

    proxy_client = proxy_client_wrapper.proxy_mcp_client
    if proxy_client is None:
        snapshot["status_code"] = 503
        snapshot["status"] = "DISCONNECTED"
        snapshot["connected"] = False
        return snapshot

    warnings: list[str] = []
    try:
        tools = await proxy_client.list_tools()
        snapshot["unlocked_tools"] = [t.name for t in tools]
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        warnings.append(f"Failed to list tools: {exc}")

    try:
        cells_res = await proxy_client.call_tool(
            "get_cells", {"includeOutputs": include_outputs}
        )
        total_count, compact_cells = _parse_cells_payload(_extract_tool_text(cells_res))
        snapshot["cell_count"] = total_count
        if include_cells:
            snapshot["cells"] = compact_cells
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        warnings.append(f"Failed to fetch cells: {exc}")

    if warnings:
        snapshot["warning"] = "; ".join(warnings)
    return snapshot


def _format_status_summary(snapshot: dict[str, Any]) -> str:
    tools = ", ".join(snapshot.get("unlocked_tools") or []) or "none"
    ws_endpoint = (
        f"ws://{snapshot.get('ws_host', '127.0.0.1')}:{snapshot['ws_port']}"
        if snapshot.get("ws_port") is not None
        else "unavailable"
    )
    lines = [
        f"Status Code: {snapshot['status_code']} ({snapshot['status']})",
        f"Connected: {snapshot['connected']}",
        f"WebSocket: {ws_endpoint}",
        f"Cells: {snapshot['cell_count'] if snapshot.get('cell_count') is not None else 'N/A'}",
        f"Unlocked Tools: {tools}",
    ]
    if snapshot.get("warning"):
        lines.append(f"Warning: {snapshot['warning']}")
    return "\n".join(lines)


def register_panel(
    mcp: FastMCP,
    session_mcp: ColabSessionProxy | None,
    registry: Any | None = None,
) -> None:
    """Register status reporting, manual attach, MCP App tools, and UI resource."""
    if getattr(mcp, "_colab_panel_registered", False):
        return
    setattr(mcp, "_colab_panel_registered", True)

    def _resolve_panel_target(session_id: str | None = None):
        if registry is not None:
            slot = registry.resolve_slot(session_id)
            return (slot.wss, slot.proxy_client) if slot is not None else (None, None)
        if session_mcp is None:
            return None, None
        return session_mcp.wss, session_mcp.proxy_client

    @mcp.resource(
        PANEL_RESOURCE_URI,
        name="Google Colab Panel",
        description="Interactive Google Colab control panel for Antigravity",
        mime_type="text/html;profile=mcp-app",
        meta={"ui": {"prefersBorder": False}},
    )
    def colab_panel_html() -> str:
        return load_panel_html()

    @mcp.tool(
        name="get_colab_status",
        description=(
            "Check the current Google Colab WebSocket connection status, returning an "
            "HTTP-style status code (200 CONNECTED or 503 DISCONNECTED), local WebSocket "
            "port, active browser session list, unlocked notebook tools, and optional cell previews."
        ),
    )
    async def get_colab_status(
        include_cells: bool = False,
        session_id: str | None = None,
    ) -> ToolResult:
        snapshot = await build_status_snapshot(
            session_mcp,
            include_cells=include_cells,
            include_outputs=False,
            registry=registry,
            session_id=session_id,
        )
        return ToolResult(
            content=[TextContent(type="text", text=_format_status_summary(snapshot))],
            structured_content=snapshot,
        )

    @mcp.tool(
        name="prepare_colab_browser_connection",
        description=(
            "Prepare manual connection coordinates (TOKEN&PORT and direct URL) without "
            "opening a browser tab or waiting. Use to attach an already-open Colab tab."
        ),
    )
    async def prepare_colab_browser_connection(
        notebook_url: str | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        try:
            wss, proxy_client = _resolve_panel_target(session_id)
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}
            return ToolResult(
                content=[TextContent(type="text", text=payload["error"])],
                structured_content=payload,
            )

        if wss is None or proxy_client is None:
            payload = {
                "ok": False,
                "error": "Runtime proxy is disabled (500 PROXY_DISABLED).",
            }
            return ToolResult(
                content=[TextContent(type="text", text=payload["error"])],
                structured_content=payload,
            )

        if hasattr(proxy_client, "ensure_ready_for_reconnect"):
            await proxy_client.ensure_ready_for_reconnect()

        try:
            info = build_connection_info(
                token=wss.token,
                port=wss.port,
                notebook_url=notebook_url,
            )
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}
            return ToolResult(
                content=[TextContent(type="text", text=payload["error"])],
                structured_content=payload,
            )

        connected = bool(proxy_client.is_connected())
        payload = {
            "ok": True,
            "connected": connected,
            "ws_port": info.port,
            "manual_token": info.manual_token,
            "connect_url": info.url,
            "notebook_url": info.notebook_url,
        }
        summary = (
            f"Manual Colab Proxy Token: {info.manual_token}\n"
            f"Target Notebook: {info.notebook_url}\n"
            f"WebSocket Port: {info.port}"
        )
        return ToolResult(
            content=[TextContent(type="text", text=summary)],
            structured_content=payload,
        )

    @mcp.tool(
        name="open_colab_panel",
        title="Colab 控制台",
        description=(
            "Open the interactive Google Colab control panel in Antigravity's side pane "
            "or sidebar to inspect connection status, switch notebooks, run cells or headless "
            "cloud kernels, transfer files, monitor background jobs, and manage GPU runtimes."
        ),
        meta=PANEL_TOOL_META,
    )
    async def open_colab_panel() -> ToolResult:
        snapshot = await build_status_snapshot(
            session_mcp,
            include_cells=True,
            include_outputs=True,
            registry=registry,
        )
        return ToolResult(
            content=[TextContent(type="text", text=_format_status_summary(snapshot))],
            structured_content=snapshot,
        )

    @mcp.tool(
        name="colab_panel_get_state",
        description="Fetch live Colab connection status and notebook cells for the UI panel.",
        meta=APP_ONLY_META,
    )
    async def colab_panel_get_state(session_id: str | None = None) -> ToolResult:
        snapshot = await build_status_snapshot(
            session_mcp,
            include_cells=True,
            include_outputs=True,
            registry=registry,
            session_id=session_id,
        )
        return ToolResult(
            content=[TextContent(type="text", text=_format_status_summary(snapshot))],
            structured_content=snapshot,
        )

    @mcp.tool(
        name="colab_panel_run_cell",
        description="Execute a specific Colab code cell from the control panel.",
        meta=APP_ONLY_META,
    )
    async def colab_panel_run_cell(
        cell_id: str,
        session_id: str | None = None,
    ) -> ToolResult:
        try:
            _, wrapper = _resolve_panel_target(session_id)
        except Exception as exc:
            wrapper = None
            resolve_err = str(exc)
        else:
            resolve_err = None

        if (
            wrapper is None
            or not wrapper.is_connected()
            or wrapper.proxy_mcp_client is None
        ):
            snapshot = await build_status_snapshot(
                session_mcp, registry=registry, session_id=session_id
            )
            payload = {
                "ok": False,
                "error": resolve_err or "Colab not connected (503)",
                "state": snapshot,
            }
            return ToolResult(
                content=[TextContent(type="text", text=payload["error"])],
                structured_content=payload,
            )

        proxy_client = wrapper.proxy_mcp_client
        try:
            run_res = await proxy_client.call_tool("run_code_cell", {"cellId": cell_id})
            output_text = _truncate(_extract_tool_text(run_res), MAX_OUTPUT_CHARS)
            snapshot = await build_status_snapshot(
                session_mcp,
                include_cells=True,
                include_outputs=True,
                registry=registry,
                session_id=session_id,
            )
            payload = {
                "ok": True,
                "run_result": {"cell_id": cell_id, "output": output_text},
                "state": snapshot,
            }
            return ToolResult(
                content=[
                    TextContent(
                        type="text",
                        text=output_text or f"Executed cell {cell_id}.",
                    )
                ],
                structured_content=payload,
            )
        except Exception as exc:
            snapshot = await build_status_snapshot(
                session_mcp,
                include_cells=True,
                include_outputs=True,
                registry=registry,
                session_id=session_id,
            )
            err = f"Failed to run cell {cell_id}: {exc}"
            return ToolResult(
                content=[TextContent(type="text", text=err)],
                structured_content={"ok": False, "error": err, "state": snapshot},
            )

    @mcp.tool(
        name="colab_panel_check_gpu",
        description="Insert and execute a !nvidia-smi cell in Colab to check GPU status.",
        meta=APP_ONLY_META,
    )
    async def colab_panel_check_gpu(session_id: str | None = None) -> ToolResult:
        try:
            _, wrapper = _resolve_panel_target(session_id)
        except Exception as exc:
            wrapper = None
            resolve_err = str(exc)
        else:
            resolve_err = None

        if (
            wrapper is None
            or not wrapper.is_connected()
            or wrapper.proxy_mcp_client is None
        ):
            snapshot = await build_status_snapshot(
                session_mcp, registry=registry, session_id=session_id
            )
            payload = {
                "ok": False,
                "error": resolve_err or "Colab not connected (503)",
                "state": snapshot,
            }
            return ToolResult(
                content=[TextContent(type="text", text=payload["error"])],
                structured_content=payload,
            )

        proxy_client = wrapper.proxy_mcp_client
        try:
            pre_res = await proxy_client.call_tool(
                "get_cells", {"includeOutputs": False}
            )
            total_count, _ = _parse_cells_payload(_extract_tool_text(pre_res))
            insert_index = total_count if total_count is not None else 0

            add_res = await proxy_client.call_tool(
                "add_code_cell",
                {
                    "cellIndex": insert_index,
                    "language": "python",
                    "code": "!nvidia-smi",
                },
            )
            cell_id = _extract_created_cell_id(_extract_tool_text(add_res))
            if not cell_id:
                post_res = await proxy_client.call_tool(
                    "get_cells", {"includeOutputs": False}
                )
                _, cells_after = _parse_cells_payload(_extract_tool_text(post_res))
                if cells_after:
                    cell_id = cells_after[-1]["id"]

            if not cell_id:
                snapshot = await build_status_snapshot(
                    session_mcp,
                    include_cells=True,
                    include_outputs=True,
                    registry=registry,
                    session_id=session_id,
                )
                err = "Created GPU check cell, but could not resolve new cell ID."
                return ToolResult(
                    content=[TextContent(type="text", text=err)],
                    structured_content={"ok": False, "error": err, "state": snapshot},
                )

            run_res = await proxy_client.call_tool("run_code_cell", {"cellId": cell_id})
            gpu_output = _truncate(_extract_tool_text(run_res), MAX_OUTPUT_CHARS)
            snapshot = await build_status_snapshot(
                session_mcp,
                include_cells=True,
                include_outputs=True,
                registry=registry,
                session_id=session_id,
            )
            payload = {
                "ok": True,
                "cell_id": cell_id,
                "gpu_output": gpu_output,
                "state": snapshot,
            }
            return ToolResult(
                content=[
                    TextContent(
                        type="text",
                        text=gpu_output or f"GPU check cell {cell_id} executed.",
                    )
                ],
                structured_content=payload,
            )
        except Exception as exc:
            snapshot = await build_status_snapshot(
                session_mcp,
                include_cells=True,
                include_outputs=True,
                registry=registry,
                session_id=session_id,
            )
            err = f"Failed to check GPU: {exc}"
            return ToolResult(
                content=[TextContent(type="text", text=err)],
                structured_content={"ok": False, "error": err, "state": snapshot},
            )
