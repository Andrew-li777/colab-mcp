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
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastmcp import Client, FastMCP

from colab_mcp import runtime


class _FakeHttpResponse:
    def __init__(self, status_code: int, text: str, headers: dict[str, str] | None = None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.text = text
        self.headers = headers or {}


class TestRuntimeClient:
    def test_normalize_runtime_spec(self):
        assert runtime._normalize_runtime_spec("cpu", "VARIANT_GPU", "standard") == {
            "variant": "VARIANT_CPU",
            "accelerator": "NONE",
            "shape": "SHAPE_STANDARD",
        }
        assert runtime._normalize_runtime_spec("t4", "gpu", "highmem") == {
            "variant": "VARIANT_GPU",
            "accelerator": "T4",
            "shape": "SHAPE_HIGHMEM",
        }

    def test_calls_official_mcp_sse_and_redacts_tokens(self):
        fake_session = Mock()
        calls: list[dict] = []

        def fake_post(url, headers=None, json=None, timeout=None):
            del url, timeout
            calls.append({"headers": headers, "body": json})
            method = json["method"]
            if method == "initialize":
                return _FakeHttpResponse(
                    200,
                    '{"jsonrpc":"2.0","id":"1","result":{"protocolVersion":"2025-06-18"}}',
                    headers={"Mcp-Session-Id": "sess-abc"},
                )
            if method == "notifications/initialized":
                return _FakeHttpResponse(202, "")
            if method == "tools/call":
                payload = {
                    "jsonrpc": "2.0",
                    "id": json["id"],
                    "result": {
                        "structuredContent": {
                            "runtimes": [
                                {
                                    "name": "runtimes/rt-1",
                                    "runtimeSpec": {
                                        "variant": "VARIANT_GPU",
                                        "accelerator": "T4",
                                        "shape": "SHAPE_STANDARD",
                                    },
                                    "connectionInfo": {
                                        "url": "https://rt-1.colab.example",
                                        "token": "secret-proxy-token",
                                        "expireTime": "2026-12-06T18:00:00Z",
                                    },
                                }
                            ]
                        },
                        "content": [{"type": "text", "text": "ok"}],
                    },
                }
                sse = f"event: message\ndata: {globals()['json'].dumps(payload)}\n\n"
                return _FakeHttpResponse(200, sse)
            raise AssertionError(method)

        fake_session.post = Mock(side_effect=fake_post)
        fake_creds = SimpleNamespace(token="adc-secret", quota_project_id="proj-1", refresh=Mock())

        with patch("colab_mcp.runtime.google.auth.default", return_value=(fake_creds, "proj-1")):
            api = runtime.ColabApiClient(session=fake_session)
            res = api.call_tool("list_runtimes", {})

        assert res["ok"] is True
        rt = res["data"]["runtimes"][0]
        assert rt["connectionInfo"] == {
            "url": "https://rt-1.colab.example",
            "expireTime": "2026-12-06T18:00:00Z",
            "hasToken": True,
        }
        assert "secret-proxy-token" not in json.dumps(res)
        assert "adc-secret" not in json.dumps(res)
        assert calls[-1]["headers"]["Mcp-Session-Id"] == "sess-abc"
        assert calls[-1]["headers"]["X-Goog-User-Project"] == "proj-1"

    @pytest.mark.asyncio
    async def test_scope_error_returns_remediation(self):
        fake_session = Mock()
        fake_session.post = Mock(
            return_value=_FakeHttpResponse(
                403,
                json.dumps(
                    {
                        "error": {
                            "code": 403,
                            "message": "Request had insufficient authentication scopes.",
                            "status": "PERMISSION_DENIED",
                        }
                    }
                ),
            )
        )
        fake_creds = SimpleNamespace(token="adc-secret", quota_project_id="proj-1", refresh=Mock())

        m = FastMCP("RuntimeScopeTest")
        with patch("colab_mcp.runtime.google.auth.default", return_value=(fake_creds, "proj-1")):
            api = runtime.ColabApiClient(session=fake_session)
            runtime.register_runtime_tools(m, api_client=api)
            async with Client(m) as client:
                res = await client.call_tool("list_colab_runtimes", {})
                assert res.structured_content["ok"] is False
                assert res.structured_content["error_code"] == "AUTH_SCOPE_REQUIRED"
                assert "auth/colaboratory" in res.structured_content["remediation"]

    @pytest.mark.asyncio
    async def test_create_and_delete_runtime_tools(self):
        fake_api = Mock(spec=runtime.ColabApiClient)
        fake_api.call_tool = Mock(
            side_effect=[
                {"ok": True, "data": {"name": "runtimes/rt-99"}, "text": "created"},
                {"ok": True, "data": {}, "text": "deleted"},
            ]
        )
        m = FastMCP("RuntimeToolsTest")
        runtime.register_runtime_tools(m, api_client=fake_api)

        async with Client(m) as client:
            c_res = await client.call_tool(
                "create_colab_runtime", {"accelerator": "T4"}
            )
            assert c_res.structured_content["ok"] is True
            called_name, called_args = fake_api.call_tool.call_args_list[0].args
            assert called_name == "create_runtime"
            assert called_args["runtime"]["runtimeSpec"]["accelerator"] == "T4"
            assert "requestId" in called_args

            d_res = await client.call_tool("delete_colab_runtime", {"name": "rt-99"})
            assert d_res.structured_content["ok"] is True
            del_name, del_args = fake_api.call_tool.call_args_list[1].args
            assert del_name == "delete_runtime"
            assert del_args == {"name": "runtimes/rt-99", "allowMissing": True}
