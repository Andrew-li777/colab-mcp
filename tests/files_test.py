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
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastmcp import Client, FastMCP
from mcp.types import TextContent

from colab_mcp import files, session


def _tool_text(text: str) -> SimpleNamespace:
    return SimpleNamespace(content=[TextContent(type="text", text=text)])


class TestPathValidation:
    def test_local_path_requires_allowlist(self, monkeypatch):
        monkeypatch.delenv(files.ALLOWED_DIRS_ENV, raising=False)
        with pytest.raises(ValueError, match="COLAB_MCP_ALLOWED_DIRS"):
            files.validate_local_path("test.txt")

    def test_local_path_rejects_outside_allowlist(self, monkeypatch):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            monkeypatch.setenv(files.ALLOWED_DIRS_ENV, d1)
            outside = Path(d2) / "secret.txt"
            with pytest.raises(ValueError, match="outside allowed directories"):
                files.validate_local_path(str(outside))

            inside = Path(d1) / "sub" / "ok.ipynb"
            assert files.validate_local_path(str(inside), require_ipynb=True) == inside.resolve()

    def test_remote_path_confined_to_content(self):
        assert str(files.validate_remote_path("data/a.csv")) == "/content/data/a.csv"
        assert str(files.validate_remote_path("/content/out.pt")) == "/content/out.pt"
        with pytest.raises(ValueError, match="inside /content"):
            files.validate_remote_path("/etc/passwd")
        with pytest.raises(ValueError, match=r"\.\."):
            files.validate_remote_path("/content/../etc/passwd")


class TestFileToolsAndNotebookSync:
    @pytest.mark.asyncio
    async def test_run_ephemeral_python_deletes_cell_on_error(self):
        proxy = session.ColabSessionProxy()
        proxy.wss = Mock(connection_live=asyncio.Event())
        proxy.wss.connection_live.set()
        proxy_client = Mock(spec=session.ColabProxyClient)
        proxy_client.is_connected.return_value = True

        mcp_client = AsyncMock()

        async def fake_call(name, args):
            if name == "get_cells":
                return _tool_text(json.dumps({"cells": []}))
            if name == "add_code_cell":
                return _tool_text(json.dumps({"cellId": "tmp-99"}))
            if name == "run_code_cell":
                raise RuntimeError("boom")
            if name == "delete_cell":
                assert args == {"cellId": "tmp-99"}
                return _tool_text("deleted")
            raise AssertionError(name)

        mcp_client.call_tool = AsyncMock(side_effect=fake_call)
        proxy_client.proxy_mcp_client = mcp_client
        proxy.proxy_client = proxy_client

        with pytest.raises(RuntimeError, match="boom"):
            await files.run_ephemeral_python(proxy, "print(1)")

        assert any(
            c.args[0] == "delete_cell" and c.args[1] == {"cellId": "tmp-99"}
            for c in mcp_client.call_tool.await_args_list
        )

    @pytest.mark.asyncio
    async def test_upload_and_download_roundtrip(self, monkeypatch):
        with tempfile.TemporaryDirectory() as allowed_dir, tempfile.TemporaryDirectory() as remote_root:
            monkeypatch.setenv(files.ALLOWED_DIRS_ENV, allowed_dir)
            src_file = Path(allowed_dir) / "sample.bin"
            payload_bytes = (b"ColabMCP-Binary-Payload-" * 5000)  # > 1 chunk (48 KiB)
            src_file.write_bytes(payload_bytes)
            expected_sha = hashlib.sha256(payload_bytes).hexdigest()

            def _map_remote(code_str: str) -> str:
                # Redirect /content inside the unit test sandbox to remote_root
                return code_str.replace('"/content', json.dumps(remote_root)[:-1]).replace(
                    "'/content", json.dumps(remote_root)[:-1].replace('"', "'")
                )

            proxy = session.ColabSessionProxy()
            proxy.wss = Mock(connection_live=asyncio.Event())
            proxy.wss.connection_live.set()
            proxy_client = Mock(spec=session.ColabProxyClient)
            proxy_client.is_connected.return_value = True
            mcp_client = AsyncMock()
            created_cells: dict[str, str] = {}

            async def fake_call(name, args):
                if name == "get_cells":
                    return _tool_text(json.dumps({"cells": []}))
                if name == "add_code_cell":
                    cid = f"tmp-{len(created_cells) + 1}"
                    created_cells[cid] = args["code"]
                    return _tool_text(json.dumps({"cellId": cid}))
                if name == "run_code_cell":
                    import io
                    import contextlib

                    code_to_run = _map_remote(created_cells[args["cellId"]])
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        exec(code_to_run, {})
                    return _tool_text(buf.getvalue())
                if name == "delete_cell":
                    return _tool_text("ok")
                raise AssertionError(name)

            mcp_client.call_tool = AsyncMock(side_effect=fake_call)
            proxy_client.proxy_mcp_client = mcp_client
            proxy.proxy_client = proxy_client

            m = FastMCP("FilesTest")
            files.register_file_tools(m, proxy)

            async with Client(m) as client:
                up_res = await client.call_tool(
                    "upload_local_file",
                    {"local_path": str(src_file), "remote_path": "/content/sub/sample.bin"},
                )
                assert up_res.structured_content["ok"] is True
                assert up_res.structured_content["size"] == len(payload_bytes)
                assert up_res.structured_content["sha256"] == expected_sha

                dest_file = Path(allowed_dir) / "downloaded.bin"
                down_res = await client.call_tool(
                    "download_colab_file",
                    {
                        "remote_path": "/content/sub/sample.bin",
                        "local_path": str(dest_file),
                    },
                )
                assert down_res.structured_content["ok"] is True
                assert down_res.structured_content["sha256"] == expected_sha
                assert dest_file.read_bytes() == payload_bytes

    @pytest.mark.asyncio
    async def test_sync_and_load_notebook(self, monkeypatch):
        with tempfile.TemporaryDirectory() as allowed_dir:
            monkeypatch.setenv(files.ALLOWED_DIRS_ENV, allowed_dir)
            nb_path = Path(allowed_dir) / "demo.ipynb"

            proxy = session.ColabSessionProxy()
            proxy.wss = Mock(connection_live=asyncio.Event())
            proxy.wss.connection_live.set()
            proxy_client = Mock(spec=session.ColabProxyClient)
            proxy_client.is_connected.return_value = True
            mcp_client = AsyncMock()

            live_cells = [
                {"id": "c1", "cell_type": "markdown", "source": ["# Heading"]},
                {
                    "id": "c2",
                    "cell_type": "code",
                    "source": ["x = 42\n", "print(x)"],
                    "outputs": [{"output_type": "stream", "text": ["42\n"]}],
                },
            ]

            async def fake_call(name, args):
                if name == "get_cells":
                    return _tool_text(json.dumps({"cells": live_cells}))
                if name == "delete_cell":
                    return _tool_text("ok")
                if name == "add_code_cell":
                    return _tool_text(json.dumps({"cellId": "new-code"}))
                if name == "add_text_cell":
                    return _tool_text(json.dumps({"cellId": "new-md"}))
                raise AssertionError(name)

            mcp_client.call_tool = AsyncMock(side_effect=fake_call)
            proxy_client.proxy_mcp_client = mcp_client
            proxy.proxy_client = proxy_client

            m = FastMCP("NbSyncTest")
            files.register_file_tools(m, proxy)

            async with Client(m) as client:
                sync_res = await client.call_tool(
                    "sync_notebook_to_local", {"local_path": str(nb_path)}
                )
                assert sync_res.structured_content["ok"] is True
                assert sync_res.structured_content["cell_count"] == 2
                saved = json.loads(nb_path.read_text(encoding="utf-8"))
                assert saved["nbformat"] == 4
                assert len(saved["cells"]) == 2
                assert saved["cells"][1]["outputs"][0]["text"] == ["42\n"]

                load_res = await client.call_tool(
                    "load_local_notebook",
                    {"local_path": str(nb_path), "replace_existing": True},
                )
                assert load_res.structured_content["ok"] is True
                assert load_res.structured_content["inserted_cells"] == 2

            called = [c.args for c in mcp_client.call_tool.await_args_list]
            assert ("delete_cell", {"cellId": "c2"}) in called
            assert ("delete_cell", {"cellId": "c1"}) in called
            assert (
                "add_text_cell",
                {"cellIndex": 0, "content": "# Heading"},
            ) in called
            assert (
                "add_code_cell",
                {"cellIndex": 1, "language": "python", "code": "x = 42\nprint(x)"},
            ) in called

    @pytest.mark.asyncio
    async def test_headless_upload_download_and_list_files(self, monkeypatch):
        from colab_mcp import runtime

        with tempfile.TemporaryDirectory() as allowed_dir:
            monkeypatch.setenv(files.ALLOWED_DIRS_ENV, allowed_dir)
            src_file = Path(allowed_dir) / "weights.bin"
            raw = b"headless-tensor-bytes" * 40
            src_file.write_bytes(raw)
            expected_sha = hashlib.sha256(raw).hexdigest()

            fake_api = Mock(spec=runtime.ColabApiClient)
            fake_api.runtime_upload_bytes = Mock(
                return_value={"size": len(raw), "sha256": expected_sha}
            )
            fake_api.runtime_download_bytes = Mock(return_value=raw)
            fake_api.runtime_list_files = Mock(
                return_value=[
                    {"name": "weights.bin", "path": "/content/weights.bin", "type": "file", "size": len(raw)}
                ]
            )

            m = FastMCP("HeadlessFilesTest")
            files.register_file_tools(m, None, api_client=fake_api)

            async with Client(m) as client:
                up = await client.call_tool(
                    "upload_local_file",
                    {
                        "local_path": str(src_file),
                        "remote_path": "/content/weights.bin",
                        "runtime_name": "runtimes/rt-1",
                    },
                )
                assert up.structured_content["ok"] is True
                assert up.structured_content["mode"] == "headless"
                assert up.structured_content["sha256"] == expected_sha

                ls = await client.call_tool(
                    "list_colab_files",
                    {"remote_dir": "/content", "runtime_name": "runtimes/rt-1"},
                )
                assert ls.structured_content["ok"] is True
                assert ls.structured_content["files"][0]["path"] == "/content/weights.bin"

                dest = Path(allowed_dir) / "back.bin"
                dl = await client.call_tool(
                    "download_colab_file",
                    {
                        "remote_path": "/content/weights.bin",
                        "local_path": str(dest),
                        "runtime_name": "runtimes/rt-1",
                    },
                )
                assert dl.structured_content["ok"] is True
                assert dl.structured_content["mode"] == "headless"
                assert dest.read_bytes() == raw
