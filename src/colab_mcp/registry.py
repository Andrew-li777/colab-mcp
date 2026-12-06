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

"""Multi-notebook browser WebSocket session registry."""

from __future__ import annotations

import asyncio
import contextlib
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
import logging
import re
import time
from typing import Any
import webbrowser

from fastmcp import Client, FastMCP
from fastmcp.dependencies import CurrentContext
from fastmcp.server.context import Context
from fastmcp.tools.tool import ToolResult
from mcp.types import TextContent

from colab_mcp.connection import build_connection_info, normalize_notebook_url
from colab_mcp.session import ColabProxyClient, ColabSessionProxy
from colab_mcp.websocket_server import ColabWebSocketServer

MAX_BROWSER_SESSIONS = 5
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")


def validate_session_id(session_id: str) -> str:
    cleaned = (session_id or "").strip()
    if not SESSION_ID_RE.match(cleaned):
        raise ValueError(
            "session_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$."
        )
    return cleaned


@dataclass
class BrowserSessionSlot:
    """Single browser WebSocket connection slot bound to one Colab tab."""

    session_id: str
    label: str
    notebook_url: str
    wss: ColabWebSocketServer | Any
    proxy_client: ColabProxyClient | Any
    exit_stack: AsyncExitStack | None = None
    watcher_task: asyncio.Task | None = None
    created_at: float = field(default_factory=time.time)
    is_primary: bool = False


class BrowserSessionRegistry:
    """Tracks one or more concurrent browser Colab sessions with a switchable active slot."""

    def __init__(
        self,
        primary_proxy: ColabSessionProxy | None = None,
        *,
        max_sessions: int = MAX_BROWSER_SESSIONS,
    ):
        self.max_sessions = max_sessions
        self._slots: dict[str, BrowserSessionSlot] = {}
        self.active_session_id = "default"
        self._counter = 1
        self._fallback_stub: Client | None = None

        if (
            primary_proxy is not None
            and primary_proxy.wss is not None
            and primary_proxy.proxy_client is not None
        ):
            self._slots["default"] = BrowserSessionSlot(
                session_id="default",
                label="Default Notebook",
                notebook_url="",
                wss=primary_proxy.wss,
                proxy_client=primary_proxy.proxy_client,
                is_primary=True,
            )

    def _get_fallback_stub(self) -> Client:
        if self._fallback_stub is None:
            self._fallback_stub = Client(FastMCP())
        return self._fallback_stub

    def active_slot(self) -> BrowserSessionSlot | None:
        slot = self._slots.get(self.active_session_id)
        if slot is not None:
            return slot
        return self._slots.get("default")

    def active_proxy_client(self) -> ColabProxyClient | Any | None:
        slot = self.active_slot()
        return slot.proxy_client if slot is not None else None

    def active_client_factory(self) -> Client:
        proxy_client = self.active_proxy_client()
        if proxy_client is not None:
            return proxy_client.client_factory()
        return self._get_fallback_stub()

    def resolve_slot(self, session_id: str | None = None) -> BrowserSessionSlot | None:
        if session_id and session_id.strip():
            cleaned = validate_session_id(session_id)
            slot = self._slots.get(cleaned)
            if slot is None:
                raise KeyError(f"Browser session '{cleaned}' does not exist.")
            return slot
        return self.active_slot()

    def resolve_proxy_client(
        self, session_id: str | None = None
    ) -> ColabProxyClient | Any | None:
        slot = self.resolve_slot(session_id)
        return slot.proxy_client if slot is not None else None

    async def _watch_slot_disconnects(self, slot: BrowserSessionSlot) -> None:
        while True:
            await slot.wss.connection_live.wait()
            while slot.wss.connection_live.is_set():
                await asyncio.sleep(0.25)
            logging.info(
                "Browser session '%s' disconnected; re-arming for reconnect",
                slot.session_id,
            )
            await slot.proxy_client.ensure_ready_for_reconnect()

    async def create_or_get_slot(
        self,
        session_id: str | None = None,
        *,
        label: str = "",
        notebook_url: str | None = None,
    ) -> BrowserSessionSlot:
        if session_id and session_id.strip():
            sid = validate_session_id(session_id)
        else:
            while True:
                self._counter += 1
                candidate = f"nb-{self._counter}"
                if candidate not in self._slots:
                    sid = candidate
                    break

        normalized_url = (
            normalize_notebook_url(notebook_url) if notebook_url and notebook_url.strip() else ""
        )

        existing = self._slots.get(sid)
        if existing is not None:
            if label and label.strip():
                existing.label = label.strip()
            if normalized_url:
                existing.notebook_url = normalized_url
            return existing

        if len(self._slots) >= self.max_sessions:
            raise ValueError(
                f"Maximum concurrent browser sessions ({self.max_sessions}) reached."
            )

        stack = AsyncExitStack()
        wss = await stack.enter_async_context(ColabWebSocketServer())
        proxy_client = await stack.enter_async_context(ColabProxyClient(wss))
        slot = BrowserSessionSlot(
            session_id=sid,
            label=(label or "").strip() or f"Notebook {sid}",
            notebook_url=normalized_url,
            wss=wss,
            proxy_client=proxy_client,
            exit_stack=stack,
            is_primary=False,
        )
        if isinstance(getattr(wss, "connection_live", None), asyncio.Event):
            slot.watcher_task = asyncio.create_task(self._watch_slot_disconnects(slot))
        self._slots[sid] = slot
        return slot

    def switch_active(self, session_id: str) -> BrowserSessionSlot:
        cleaned = validate_session_id(session_id)
        slot = self._slots.get(cleaned)
        if slot is None:
            raise KeyError(f"Browser session '{cleaned}' does not exist.")
        self.active_session_id = cleaned
        return slot

    async def close_slot(self, session_id: str) -> None:
        cleaned = validate_session_id(session_id)
        if cleaned == "default":
            raise ValueError("Cannot close primary 'default' browser session.")
        slot = self._slots.pop(cleaned, None)
        if slot is None:
            raise KeyError(f"Browser session '{cleaned}' does not exist.")

        if slot.watcher_task is not None:
            slot.watcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await slot.watcher_task
        if slot.exit_stack is not None:
            with contextlib.suppress(Exception):
                await slot.exit_stack.aclose()

        if self.active_session_id == cleaned:
            self.active_session_id = "default" if "default" in self._slots else next(
                iter(self._slots), "default"
            )

    def list_slots_summary(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for sid, slot in self._slots.items():
            connected = bool(slot.proxy_client.is_connected()) if slot.proxy_client else False
            ws_host = getattr(slot.wss, "host", "127.0.0.1") if slot.wss else "127.0.0.1"
            ws_port = getattr(slot.wss, "port", None) if slot.wss else None
            out.append(
                {
                    "session_id": sid,
                    "label": slot.label,
                    "notebook_url": slot.notebook_url,
                    "connected": connected,
                    "status_code": 200 if connected else 503,
                    "status": "CONNECTED" if connected else "DISCONNECTED",
                    "ws_host": ws_host,
                    "ws_port": ws_port,
                    "is_active": sid == self.active_session_id,
                    "is_primary": slot.is_primary,
                }
            )
        return out

    async def cleanup(self) -> None:
        for sid in list(self._slots.keys()):
            if sid == "default":
                continue
            with contextlib.suppress(Exception):
                await self.close_slot(sid)


def _result(payload: dict[str, Any], message: str) -> ToolResult:
    return ToolResult(
        content=[TextContent(type="text", text=message)],
        structured_content=payload,
    )


def register_registry_tools(
    mcp: FastMCP, registry: BrowserSessionRegistry | None
) -> None:
    """Register multi-notebook browser session management tools."""
    if getattr(mcp, "_colab_registry_registered", False):
        return
    setattr(mcp, "_colab_registry_registered", True)

    @mcp.tool(
        name="list_colab_browser_sessions",
        description=(
            "List all registered Colab browser WebSocket sessions, their connection status, "
            "ports, and which session is currently active."
        ),
    )
    async def list_colab_browser_sessions() -> ToolResult:
        if registry is None:
            payload = {
                "ok": False,
                "error": "Browser session registry is unavailable (500 PROXY_DISABLED).",
                "sessions": [],
            }
            return _result(payload, payload["error"])

        sessions = registry.list_slots_summary()
        payload = {
            "ok": True,
            "active_session_id": registry.active_session_id,
            "sessions": sessions,
        }
        lines = [
            f"{'* ' if s['is_active'] else '  '}{s['session_id']} ({s['label']}): "
            f"{s['status_code']} {s['status']} ws://{s['ws_host']}:{s['ws_port']}"
            for s in sessions
        ]
        return _result(payload, "\n".join(lines) or "No browser sessions registered.")

    @mcp.tool(
        name="open_colab_browser_session",
        description=(
            "Open or create a named Colab browser session slot for multi-notebook work. "
            "Set open_browser=False to receive a manual TOKEN&PORT without opening a tab."
        ),
    )
    async def open_colab_browser_session(
        session_id: str | None = None,
        label: str = "",
        notebook_url: str | None = None,
        activate: bool = True,
        open_browser: bool = True,
        force_reopen: bool = False,
        ctx: Context = CurrentContext(),
    ) -> ToolResult:
        if registry is None:
            payload = {
                "ok": False,
                "error": "Browser session registry is unavailable (500 PROXY_DISABLED).",
            }
            return _result(payload, payload["error"])

        try:
            slot = await registry.create_or_get_slot(
                session_id, label=label, notebook_url=notebook_url
            )
            target_url = (
                notebook_url if notebook_url and notebook_url.strip() else slot.notebook_url or None
            )
            info = build_connection_info(
                token=slot.wss.token,
                port=slot.wss.port,
                notebook_url=target_url,
            )
            slot.notebook_url = info.notebook_url
            if activate:
                registry.switch_active(slot.session_id)
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}
            return _result(payload, payload["error"])

        already_connected = bool(slot.proxy_client.is_connected())
        if hasattr(slot.proxy_client, "ensure_ready_for_reconnect"):
            await slot.proxy_client.ensure_ready_for_reconnect()

        if not open_browser:
            with contextlib.suppress(Exception):
                await ctx.send_tool_list_changed()
            payload = {
                "ok": True,
                "session_id": slot.session_id,
                "label": slot.label,
                "connected": already_connected,
                "is_active": slot.session_id == registry.active_session_id,
                "ws_port": info.port,
                "manual_token": info.manual_token,
                "connect_url": info.url,
                "notebook_url": info.notebook_url,
            }
            return _result(
                payload,
                f"Session '{slot.session_id}' ready for manual attach: {info.manual_token}",
            )

        if not already_connected or force_reopen:
            webbrowser.open_new(info.url)
            await slot.proxy_client.await_proxy_connection()

        connected = bool(slot.proxy_client.is_connected())
        with contextlib.suppress(Exception):
            await ctx.send_tool_list_changed()

        payload = {
            "ok": connected,
            "session_id": slot.session_id,
            "label": slot.label,
            "connected": connected,
            "is_active": slot.session_id == registry.active_session_id,
            "ws_port": info.port,
            "notebook_url": info.notebook_url,
        }
        msg = (
            f"Browser session '{slot.session_id}' connected on port {info.port}."
            if connected
            else f"Timed out waiting for browser session '{slot.session_id}' to connect."
        )
        return _result(payload, msg)

    @mcp.tool(
        name="switch_colab_browser_session",
        description="Switch the active Colab browser session used by notebook editing tools.",
    )
    async def switch_colab_browser_session(
        session_id: str,
        ctx: Context = CurrentContext(),
    ) -> ToolResult:
        if registry is None:
            payload = {"ok": False, "error": "Browser session registry is unavailable."}
            return _result(payload, payload["error"])

        try:
            slot = registry.switch_active(session_id)
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}
            return _result(payload, payload["error"])

        with contextlib.suppress(Exception):
            await ctx.send_tool_list_changed()

        connected = bool(slot.proxy_client.is_connected())
        payload = {
            "ok": True,
            "active_session_id": slot.session_id,
            "label": slot.label,
            "connected": connected,
            "status_code": 200 if connected else 503,
            "ws_port": slot.wss.port,
            "notebook_url": slot.notebook_url,
        }
        return _result(
            payload,
            f"Switched active Colab browser session to '{slot.session_id}' ({payload['status_code']}).",
        )

    @mcp.tool(
        name="close_colab_browser_session",
        description="Close a secondary Colab browser session slot (the primary 'default' slot remains open).",
    )
    async def close_colab_browser_session(
        session_id: str,
        ctx: Context = CurrentContext(),
    ) -> ToolResult:
        if registry is None:
            payload = {"ok": False, "error": "Browser session registry is unavailable."}
            return _result(payload, payload["error"])

        try:
            await registry.close_slot(session_id)
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}
            return _result(payload, payload["error"])

        with contextlib.suppress(Exception):
            await ctx.send_tool_list_changed()

        payload = {
            "ok": True,
            "closed_session_id": session_id,
            "active_session_id": registry.active_session_id,
        }
        return _result(
            payload,
            f"Closed browser session '{session_id}'. Active session: '{registry.active_session_id}'.",
        )
