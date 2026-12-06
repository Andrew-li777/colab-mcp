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
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastmcp import Client, FastMCP
from mcp.types import TextContent

from colab_mcp import panel, session


def _make_tool_result(text: str) -> SimpleNamespace:
    return SimpleNamespace(content=[TextContent(type="text", text=text)])


def _make_session_proxy(*, connected: bool) -> session.ColabSessionProxy:
    proxy = session.ColabSessionProxy()
    wss = Mock()
    wss.host = "localhost"
    wss.port = 54321
    wss.token = "super-secret-token"
    wss.connection_live = asyncio.Event()
    if connected:
        wss.connection_live.set()

    proxy_client = Mock(spec=session.ColabProxyClient)
    proxy_client.wss = wss
    proxy_client.is_connected.return_value = connected

    if connected:
        mcp_client = AsyncMock()
        mcp_client.list_tools = AsyncMock(
            return_value=[
                SimpleNamespace(name="get_cells"),
                SimpleNamespace(name="add_code_cell"),
                SimpleNamespace(name="run_code_cell"),
            ]
        )
        cells_payload = json.dumps(
            {
                "cells": [
                    {
                        "id": "cell-1",
                        "cell_type": "markdown",
                        "source": ["# Title\n", "Notes"],
                    },
                    {
                        "id": "cell-2",
                        "cell_type": "code",
                        "source": ["print('hello')"],
                        "outputs": [
                            {"output_type": "stream", "text": ["hello\n"]}
                        ],
                    },
                ]
            }
        )
        mcp_client.call_tool = AsyncMock(
            return_value=_make_tool_result(cells_payload)
        )
        proxy_client.proxy_mcp_client = mcp_client
    else:
        proxy_client.proxy_mcp_client = None

    proxy.wss = wss
    proxy.proxy_client = proxy_client
    return proxy


class TestBuildStatusSnapshot:
    @pytest.mark.asyncio
    async def test_proxy_disabled(self):
        snap = await panel.build_status_snapshot(None)
        assert snap["status_code"] == 500
        assert snap["status"] == "PROXY_DISABLED"
        assert snap["connected"] is False
        assert snap["ws_port"] is None
        assert snap["cells"] == []

    @pytest.mark.asyncio
    async def test_disconnected_never_leaks_token(self):
        proxy = _make_session_proxy(connected=False)
        snap = await panel.build_status_snapshot(proxy, include_cells=True)
        assert snap["status_code"] == 503
        assert snap["status"] == "DISCONNECTED"
        assert snap["connected"] is False
        assert snap["ws_host"] == "localhost"
        assert snap["ws_port"] == 54321
        assert snap["cell_count"] is None
        assert snap["unlocked_tools"] == []
        assert "super-secret-token" not in json.dumps(snap)

    @pytest.mark.asyncio
    async def test_connected_with_cells(self):
        proxy = _make_session_proxy(connected=True)
        snap = await panel.build_status_snapshot(
            proxy, include_cells=True, include_outputs=True
        )
        assert snap["status_code"] == 200
        assert snap["status"] == "CONNECTED"
        assert snap["connected"] is True
        assert snap["ws_port"] == 54321
        assert snap["cell_count"] == 2
        assert snap["unlocked_tools"] == [
            "get_cells",
            "add_code_cell",
            "run_code_cell",
        ]
        assert len(snap["cells"]) == 2
        assert snap["cells"][0]["id"] == "cell-1"
        assert snap["cells"][0]["source"] == "# Title\nNotes"
        assert snap["cells"][1]["id"] == "cell-2"
        assert snap["cells"][1]["output_preview"] == "hello"
        assert "super-secret-token" not in json.dumps(snap)


class TestRegisterPanel:
    @pytest.mark.asyncio
    async def test_tools_and_resources_metadata(self):
        m = FastMCP(name="TestPanel")
        proxy = _make_session_proxy(connected=False)
        panel.register_panel(m, proxy)

        async with Client(m) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert "get_colab_status" in tools
            assert "open_colab_panel" in tools
            assert "colab_panel_get_state" in tools
            assert "colab_panel_run_cell" in tools
            assert "colab_panel_check_gpu" in tools

            panel_meta = tools["open_colab_panel"].meta
            assert panel_meta["ui"]["resourceUri"] == panel.PANEL_RESOURCE_URI
            entrypoints = panel_meta["com.google.antigravity/ui"]["entrypoints"]
            assert entrypoints == [
                {"type": "aux_pane", "title": "Colab"},
                {"type": "global", "title": "Colab"},
            ]

            for app_tool in (
                "colab_panel_get_state",
                "colab_panel_run_cell",
                "colab_panel_check_gpu",
            ):
                assert tools[app_tool].meta["ui"]["visibility"] == ["app"]

            resources = {str(r.uri): r for r in await client.list_resources()}
            assert panel.PANEL_RESOURCE_URI in resources
            res = resources[panel.PANEL_RESOURCE_URI]
            assert res.mimeType == "text/html;profile=mcp-app"

            contents = await client.read_resource(panel.PANEL_RESOURCE_URI)
            assert len(contents) == 1
            assert "<!doctype html>" in contents[0].text.lower()

    @pytest.mark.asyncio
    async def test_open_panel_and_disconnected_actions(self):
        m = FastMCP(name="TestDisconnected")
        proxy = _make_session_proxy(connected=False)
        panel.register_panel(m, proxy)

        async with Client(m) as client:
            res = await client.call_tool("open_colab_panel", {})
            assert res.structured_content["status_code"] == 503
            assert res.structured_content["connected"] is False

            status_res = await client.call_tool("get_colab_status", {})
            assert status_res.structured_content["status_code"] == 503
            assert "super-secret-token" not in json.dumps(status_res.structured_content)

            prep_res = await client.call_tool(
                "prepare_colab_browser_connection",
                {"notebook_url": "https://colab.research.google.com/drive/abc123"},
            )
            assert prep_res.structured_content["ok"] is True
            assert prep_res.structured_content["manual_token"] == "super-secret-token&54321"
            assert (
                prep_res.structured_content["notebook_url"]
                == "https://colab.research.google.com/drive/abc123"
            )

            run_res = await client.call_tool(
                "colab_panel_run_cell", {"cell_id": "cell-1"}
            )
            assert run_res.structured_content["ok"] is False
            assert "503" in run_res.structured_content["error"]

            gpu_res = await client.call_tool("colab_panel_check_gpu", {})
            assert gpu_res.structured_content["ok"] is False
            assert "503" in gpu_res.structured_content["error"]

    @pytest.mark.asyncio
    async def test_connected_run_cell_and_check_gpu(self):
        m = FastMCP(name="TestConnected")
        proxy = _make_session_proxy(connected=True)
        mcp_client = proxy.proxy_client.proxy_mcp_client

        cells_before = json.dumps(
            {
                "cells": [
                    {"id": "cell-1", "cell_type": "code", "source": ["x = 1"]}
                ]
            }
        )
        cells_after = json.dumps(
            {
                "cells": [
                    {"id": "cell-1", "cell_type": "code", "source": ["x = 1"]},
                    {
                        "id": "gpu-cell-9",
                        "cell_type": "code",
                        "source": ["!nvidia-smi"],
                        "outputs": [
                            {"output_type": "stream", "text": ["Tesla T4\n"]}
                        ],
                    },
                ]
            }
        )

        async def fake_call_tool(name, args):
            if name == "get_cells":
                return _make_tool_result(
                    cells_after if args.get("includeOutputs") else cells_before
                )
            if name == "add_code_cell":
                assert args == {
                    "cellIndex": 1,
                    "language": "python",
                    "code": "!nvidia-smi",
                }
                return _make_tool_result(json.dumps({"cellId": "gpu-cell-9"}))
            if name == "run_code_cell":
                if args["cellId"] == "gpu-cell-9":
                    return _make_tool_result("Tesla T4\n")
                return _make_tool_result("ran cell-1")
            raise AssertionError(f"Unexpected tool call: {name} {args}")

        mcp_client.call_tool = AsyncMock(side_effect=fake_call_tool)
        panel.register_panel(m, proxy)

        async with Client(m) as client:
            run_res = await client.call_tool(
                "colab_panel_run_cell", {"cell_id": "cell-1"}
            )
            assert run_res.structured_content["ok"] is True
            assert run_res.structured_content["run_result"] == {
                "cell_id": "cell-1",
                "output": "ran cell-1",
            }

            gpu_res = await client.call_tool("colab_panel_check_gpu", {})
            assert gpu_res.structured_content["ok"] is True
            assert gpu_res.structured_content["cell_id"] == "gpu-cell-9"
            assert "Tesla T4" in gpu_res.structured_content["gpu_output"]
            assert gpu_res.structured_content["state"]["cell_count"] == 2

    def test_load_panel_html_env_override(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmp_dir:
            custom = Path(tmp_dir) / "custom.html"
            custom.write_text("<html>custom</html>", encoding="utf-8")
            monkeypatch.setenv(panel.PANEL_UI_ENV_VAR, str(custom))
            assert panel.load_panel_html() == "<html>custom</html>"
