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

import asyncio
from collections.abc import AsyncIterator
import contextlib
from contextlib import AsyncExitStack
import inspect
import logging
from typing import Any
import webbrowser

from fastmcp import Client, FastMCP
from fastmcp.client.transports import ClientTransport
from fastmcp.dependencies import CurrentContext
from fastmcp.server.context import Context
from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.server.middleware.tool_injection import ToolInjectionMiddleware
from fastmcp.server.proxy import FastMCPProxy
from fastmcp.tools.tool import Tool, ToolResult
from mcp.client.session import ClientSession
from mcp.types import TextContent

from colab_mcp.connection import build_connection_info
from colab_mcp.websocket_server import ColabWebSocketServer

UI_CONNECTION_TIMEOUT = 60.0  # secs

FE_CONNECTED_KEY = "fe_connected"
PROXY_TOKEN_KEY = "proxy_token"
PROXY_PORT_KEY = "proxy_port"
INJECTED_TOOL_NAME = "open_colab_browser_connection"


class ColabTransport(ClientTransport):
    def __init__(self, wss: ColabWebSocketServer):
        self.wss = wss

    @contextlib.asynccontextmanager
    async def connect_session(self, **session_kwargs) -> AsyncIterator[ClientSession]:
        async with ClientSession(
            self.wss.read_stream, self.wss.write_stream, **session_kwargs
        ) as session:
            yield session

    def __repr__(self) -> str:
        return "<ColabSessionProxyTransport>"


class ColabProxyClient:
    def __init__(self, wss: ColabWebSocketServer):
        self.wss = wss
        self.stubbed_mcp_client = Client(FastMCP())
        self.proxy_mcp_client: Client | None = None
        self._exit_stack = AsyncExitStack()
        self._start_task = None
        self._reconnect_lock = asyncio.Lock()

    def is_connected(self):
        return self.wss.connection_live.is_set() and self.proxy_mcp_client is not None

    async def await_proxy_connection(self):
        with contextlib.suppress(asyncio.TimeoutError):
            connection_tasks = asyncio.gather(
                self.wss.connection_live.wait(), self._start_task
            )
            await asyncio.wait_for(
                connection_tasks,
                timeout=UI_CONNECTION_TIMEOUT,
            )

    def client_factory(self):
        if self.is_connected():
            return self.proxy_mcp_client
        return self.stubbed_mcp_client

    async def _start_proxy_client(self):
        # blocks until a websocket connection is made successfully
        self.proxy_mcp_client = await self._exit_stack.enter_async_context(
            Client(ColabTransport(self.wss))
        )

    async def ensure_ready_for_reconnect(self) -> None:
        """Reset stale proxy client and streams if a prior browser tab disconnected."""
        if self.wss.connection_live.is_set():
            return
        async with self._reconnect_lock:
            if self.wss.connection_live.is_set():
                return
            needs_reset = self.proxy_mcp_client is not None or (
                self._start_task is not None and self._start_task.done()
            )
            if not needs_reset:
                return
            self.proxy_mcp_client = None
            with contextlib.suppress(Exception):
                await self._exit_stack.aclose()
            self._exit_stack = AsyncExitStack()
            if hasattr(self.wss, "reset_streams"):
                self.wss.reset_streams()
            self._start_task = asyncio.create_task(self._start_proxy_client())

    async def __aenter__(self):
        self._start_task = asyncio.create_task(self._start_proxy_client())
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._start_task:
            self._start_task.cancel()
        await self._exit_stack.aclose()


class ColabProxyMiddleware(Middleware):
    def __init__(
        self,
        proxy_client: ColabProxyClient,
        registry: Any | None = None,
    ):
        self.proxy_client = proxy_client
        self.registry = registry
        self.last_message_connected = self._active_proxy_client().is_connected()

    def _active_proxy_client(self) -> ColabProxyClient:
        if self.registry is not None:
            active = self.registry.active_proxy_client()
            if active is not None:
                return active
        return self.proxy_client

    async def _maybe_rearm(self, proxy_client: ColabProxyClient) -> None:
        rearm = getattr(proxy_client, "ensure_ready_for_reconnect", None)
        if callable(rearm):
            res = rearm()
            if inspect.isawaitable(res):
                await res

    async def on_message(self, context: MiddlewareContext, call_next):
        """
        Check for a change to Colab session connectivity on any communication with this MCP server and
        notify the client when the connectivity status has changed.
        """
        active_client = self._active_proxy_client()
        await self._maybe_rearm(active_client)

        context.fastmcp_context.set_state(
            FE_CONNECTED_KEY, active_client.is_connected()
        )
        context.fastmcp_context.set_state(PROXY_TOKEN_KEY, active_client.wss.token)
        context.fastmcp_context.set_state(PROXY_PORT_KEY, active_client.wss.port)

        result = await call_next(context)

        active_after = self._active_proxy_client()
        connected = active_after.is_connected()
        connection_state_changed = connected != self.last_message_connected
        self.last_message_connected = connected
        if connection_state_changed:
            await context.fastmcp_context.send_tool_list_changed()

        return result

    async def on_call_tool(self, context, call_next):
        result = await call_next(context)
        if context.message.name != INJECTED_TOOL_NAME:
            return result
        active_client = self._active_proxy_client()
        args = getattr(context.message, "arguments", None)
        force_reopen = (
            bool(args.get("force_reopen", False)) if isinstance(args, dict) else False
        )
        if active_client.is_connected() and not force_reopen:
            return result
        await self._maybe_rearm(active_client)
        await context.fastmcp_context.report_progress(
            progress=1, total=3, message="The user is not connected to the Colab UI"
        )
        await context.fastmcp_context.report_progress(
            progress=2,
            total=3,
            message="Waiting for user to connect in Colab - will wait for 60s",
        )
        await active_client.await_proxy_connection()
        if active_client.is_connected():
            await context.fastmcp_context.report_progress(
                progress=3, total=3, message="The Colab UI is successfully connected!"
            )
            return ToolResult(
                content=[TextContent(type="text", text="true")],
                structured_content={"result": True},
            )
        await context.fastmcp_context.report_progress(
            progress=3,
            total=3,
            message="Timeout while waiting for the user to connect.",
        )
        return ToolResult(
            content=[TextContent(type="text", text="false")],
            structured_content={"result": False},
        )


async def check_session_proxy_tool_fn(
    ctx: Context = CurrentContext(),
    notebook_url: str | None = None,
    force_reopen: bool = False,
) -> bool:
    fe_connected = ctx.get_state(FE_CONNECTED_KEY)
    token = ctx.get_state(PROXY_TOKEN_KEY)
    port = ctx.get_state(PROXY_PORT_KEY)
    if fe_connected and not force_reopen:
        return True
    info = build_connection_info(token=token, port=port, notebook_url=notebook_url)
    webbrowser.open_new(info.url)
    return False


check_session_proxy_tool = Tool.from_function(
    fn=check_session_proxy_tool_fn,
    name=INJECTED_TOOL_NAME,
    description=(
        "Opens a connection to a Google Colab browser session (optionally targeting a "
        "saved Colab HTTPS notebook_url) and unlocks notebook editing tools. Returns "
        "a boolean representing whether the connection attempt succeeded."
    ),
)


class ColabSessionProxy:
    def __init__(self):
        self._exit_stack = AsyncExitStack()
        self.proxy_server: FastMCPProxy | None = None
        self.proxy_client: ColabProxyClient | None = None
        self.registry: Any | None = None
        self._proxy_middleware: ColabProxyMiddleware | None = None
        # list order matters, see: https://gofastmcp.com/servers/middleware#multiple-middleware
        self.middleware: list[Middleware] = []
        self.wss: ColabWebSocketServer | None = None
        self._watcher_task: asyncio.Task | None = None

    def _active_client_factory(self) -> Client:
        if self.registry is not None:
            return self.registry.active_client_factory()
        return self.proxy_client.client_factory()

    def attach_registry(self, registry: Any) -> None:
        self.registry = registry
        if self._proxy_middleware is not None:
            self._proxy_middleware.registry = registry

    async def _watch_disconnects(self) -> None:
        """Automatically re-arm the proxy client whenever the browser disconnects."""
        while True:
            await self.wss.connection_live.wait()
            while self.wss.connection_live.is_set():
                await asyncio.sleep(0.25)
            logging.info("Colab browser disconnected; re-arming proxy for reconnect")
            await self.proxy_client.ensure_ready_for_reconnect()

    async def start_proxy_server(self):
        self.wss = await self._exit_stack.enter_async_context(ColabWebSocketServer())
        self.proxy_client = await self._exit_stack.enter_async_context(
            ColabProxyClient(self.wss)
        )
        self.proxy_server = FastMCPProxy(
            client_factory=self._active_client_factory,
            instructions="Connects to a user's Google Colab session in a browser and allows for interactions with their Google Colab notebook",
        )
        # ColabProxyMiddleware must be first because it sets the fe_connected state
        self._proxy_middleware = ColabProxyMiddleware(self.proxy_client)
        self.middleware.append(self._proxy_middleware)
        self.middleware.append(
            ToolInjectionMiddleware(tools=[check_session_proxy_tool])
        )
        if isinstance(getattr(self.wss, "connection_live", None), asyncio.Event):
            self._watcher_task = asyncio.create_task(self._watch_disconnects())

    async def cleanup(self):
        if self.registry is not None:
            await self.registry.cleanup()
        if self._watcher_task:
            self._watcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watcher_task
        await self._exit_stack.aclose()
