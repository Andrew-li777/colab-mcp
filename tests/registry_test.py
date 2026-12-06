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
import json

from fastmcp import Client, FastMCP
import pytest
import websockets

from colab_mcp import registry, session


class TestBrowserSessionRegistry:
    @pytest.mark.asyncio
    async def test_multi_browser_sessions_concurrent_and_switching(self):
        proxy = session.ColabSessionProxy()
        await proxy.start_proxy_server()
        reg = registry.BrowserSessionRegistry(proxy, max_sessions=2)
        proxy.attach_registry(reg)

        m = FastMCP("RegistryTest")
        registry.register_registry_tools(m, reg)

        try:
            async with Client(m) as client:
                init_list = await client.call_tool("list_colab_browser_sessions", {})
                assert init_list.structured_content["ok"] is True
                assert init_list.structured_content["active_session_id"] == "default"
                assert "ws_port" in init_list.structured_content["sessions"][0]
                assert proxy.wss.token not in json.dumps(init_list.structured_content)

                prep2 = await client.call_tool(
                    "open_colab_browser_session",
                    {
                        "session_id": "nb-two",
                        "label": "Training NB",
                        "notebook_url": "https://colab.research.google.com/drive/1abc",
                        "activate": False,
                        "open_browser": False,
                    },
                )
                assert prep2.structured_content["ok"] is True
                assert prep2.structured_content["session_id"] == "nb-two"
                port2 = prep2.structured_content["ws_port"]
                assert port2 != proxy.wss.port
                slot2 = reg.resolve_slot("nb-two")
                assert slot2 is not None

                # Enforce max_sessions=2
                over = await client.call_tool(
                    "open_colab_browser_session",
                    {"session_id": "nb-three", "open_browser": False},
                )
                assert over.structured_content["ok"] is False
                assert "Maximum concurrent browser sessions" in over.structured_content["error"]

                # Connect two real browser WebSocket clients concurrently
                ws1 = await websockets.connect(
                    f"ws://127.0.0.1:{proxy.wss.port}",
                    origin="https://colab.research.google.com",
                    subprotocols=["mcp"],
                    additional_headers={"Authorization": f"Bearer {proxy.wss.token}"},
                )
                ws2 = await websockets.connect(
                    f"ws://127.0.0.1:{port2}",
                    origin="https://colab.google.com",
                    subprotocols=["mcp"],
                    additional_headers={"Authorization": f"Bearer {slot2.wss.token}"},
                )
                await asyncio.sleep(0.1)

                try:
                    assert reg.resolve_proxy_client("default").wss.connection_live.is_set()
                    assert slot2.wss.connection_live.is_set()
                    assert reg.active_session_id == "default"
                    assert reg.active_client_factory() is proxy.proxy_client.client_factory()

                    # Switch active session -> nb-two
                    sw = await client.call_tool(
                        "switch_colab_browser_session", {"session_id": "nb-two"}
                    )
                    assert sw.structured_content["ok"] is True
                    assert sw.structured_content["active_session_id"] == "nb-two"
                    assert reg.active_proxy_client() is slot2.proxy_client

                    # Refuses closing primary 'default'
                    bad_close = await client.call_tool(
                        "close_colab_browser_session", {"session_id": "default"}
                    )
                    assert bad_close.structured_content["ok"] is False

                    # Closing active secondary slot falls back cleanly to 'default'
                    cl = await client.call_tool(
                        "close_colab_browser_session", {"session_id": "nb-two"}
                    )
                    assert cl.structured_content["ok"] is True
                    assert cl.structured_content["active_session_id"] == "default"
                    assert reg.active_session_id == "default"
                finally:
                    await ws1.close()
                    await ws2.close()
        finally:
            await proxy.cleanup()
