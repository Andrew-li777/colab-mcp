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

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastmcp import Client, FastMCP
import requests

from colab_mcp import runtime


class _FakeHttpResponse:
    def __init__(self, status_code: int, text: str, headers: dict[str, str] | None = None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.text = text
        self.headers = headers or {}

    def json(self):
        return json.loads(self.text)

    def close(self):
        pass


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
        assert runtime._normalize_runtime_spec("V5E1", "VARIANT_GPU", "SHAPE_STANDARD") == {
            "variant": "VARIANT_TPU",
            "accelerator": "V5E1",
            "shape": "SHAPE_STANDARD",
        }
        assert runtime._normalize_runtime_spec("V6E1", "VARIANT_GPU", "standard") == {
            "variant": "VARIANT_TPU",
            "accelerator": "V6E1",
            "shape": "SHAPE_STANDARD",
        }
        assert runtime._normalize_runtime_spec("V100", "VARIANT_GPU", "standard") == {
            "variant": "VARIANT_GPU",
            "accelerator": "V100",
            "shape": "SHAPE_STANDARD",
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

    def test_concurrent_call_tool_initializes_once(self):
        fake_session = Mock()
        probe_lock = threading.Lock()
        in_flight = 0
        max_in_flight = 0
        init_count = 0

        def fake_post(url, headers=None, json=None, timeout=None):
            nonlocal in_flight, max_in_flight, init_count
            del url, headers, timeout
            with probe_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                method = json["method"]
                if method == "initialize":
                    time.sleep(0.05)
                    with probe_lock:
                        init_count += 1
                    return _FakeHttpResponse(
                        200,
                        '{"jsonrpc":"2.0","id":"1","result":{"protocolVersion":"2025-06-18"}}',
                        headers={"Mcp-Session-Id": "sess-concurrent"},
                    )
                if method == "notifications/initialized":
                    return _FakeHttpResponse(202, "")
                if method == "tools/call":
                    tool_name = json["params"]["name"]
                    payload = {
                        "jsonrpc": "2.0",
                        "id": json["id"],
                        "result": {
                            "structuredContent": {"tool": tool_name},
                            "content": [{"type": "text", "text": tool_name}],
                        },
                    }
                    return _FakeHttpResponse(200, globals()["json"].dumps(payload))
                raise AssertionError(method)
            finally:
                with probe_lock:
                    in_flight -= 1

        fake_session.post = Mock(side_effect=fake_post)
        fake_creds = SimpleNamespace(
            valid=True, token="adc-secret", quota_project_id="proj-1", refresh=Mock()
        )

        with patch("colab_mcp.runtime.google.auth.default", return_value=(fake_creds, "proj-1")):
            api = runtime.ColabApiClient(session=fake_session)
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [
                    pool.submit(api.call_tool, "get_subscription", {}),
                    pool.submit(api.call_tool, "list_runtime_specs", {}),
                    pool.submit(api.call_tool, "list_runtimes", {}),
                ]
                results = [f.result(timeout=5) for f in futures]

        assert init_count == 1
        assert max_in_flight == 1
        assert [r["data"]["tool"] for r in results] == [
            "get_subscription",
            "list_runtime_specs",
            "list_runtimes",
        ]

    def test_network_error_maps_to_structured_colab_api_error(self):
        fake_session = Mock()
        fake_session.post = Mock(side_effect=requests.Timeout("timed out"))
        fake_creds = SimpleNamespace(
            valid=True, token="adc-secret", quota_project_id="proj-1", refresh=Mock()
        )

        with patch("colab_mcp.runtime.google.auth.default", return_value=(fake_creds, "proj-1")):
            api = runtime.ColabApiClient(session=fake_session)
            api._session_id = "stale-sess"
            with pytest.raises(runtime.ColabApiError) as exc_info:
                api.call_tool("list_runtimes", {})

        assert exc_info.value.error_code == "NETWORK_ERROR"
        assert api._session_id is None

    def test_stateless_endpoint_initializes_once(self):
        fake_session = Mock()
        init_count = 0

        def fake_post(url, headers=None, json=None, timeout=None):
            nonlocal init_count
            del url, headers, timeout
            method = json["method"]
            if method == "initialize":
                init_count += 1
                return _FakeHttpResponse(
                    200,
                    '{"jsonrpc":"2.0","id":"1","result":{"protocolVersion":"2025-06-18"}}',
                )
            if method == "notifications/initialized":
                return _FakeHttpResponse(202, "")
            if method == "tools/call":
                payload = {
                    "jsonrpc": "2.0",
                    "id": json["id"],
                    "result": {
                        "structuredContent": {"tool": json["params"]["name"]},
                        "content": [{"type": "text", "text": json["params"]["name"]}],
                    },
                }
                return _FakeHttpResponse(200, globals()["json"].dumps(payload))
            raise AssertionError(method)

        fake_session.post = Mock(side_effect=fake_post)
        fake_creds = SimpleNamespace(
            valid=True, token="adc-secret", quota_project_id="proj-1", refresh=Mock()
        )

        with patch("colab_mcp.runtime.google.auth.default", return_value=(fake_creds, "proj-1")):
            api = runtime.ColabApiClient(session=fake_session)
            r1 = api.call_tool("get_subscription", {})
            r2 = api.call_tool("list_runtimes", {})

        assert r1["data"]["tool"] == "get_subscription"
        assert r2["data"]["tool"] == "list_runtimes"
        assert init_count == 1
        assert api._initialized is True

    def test_get_token_skips_gcloud_subprocess_when_quota_project_set(self):
        fake_creds = SimpleNamespace(
            valid=True, token="adc-secret", quota_project_id=None, refresh=Mock()
        )
        sentinel = Mock(side_effect=AssertionError("should not spawn gcloud"))

        def fake_default(quota_project_id=None):
            assert quota_project_id == "proj-env"
            proj = runtime.google_cloud_sdk.get_project_id()
            return fake_creds, proj

        with (
            patch.object(runtime.google_cloud_sdk, "get_project_id", sentinel),
            patch("colab_mcp.runtime.google.auth.default", side_effect=fake_default),
        ):
            api = runtime.ColabApiClient(quota_project="proj-env", session=Mock())
            token, project = api._get_token_and_project()
            assert runtime.google_cloud_sdk.get_project_id is sentinel

        assert token == "adc-secret"
        assert project == "proj-env"
        assert sentinel.call_count == 0

    def test_safe_gcloud_subprocess_passes_devnull_stdin_and_timeout(self):
        with patch(
            "colab_mcp.runtime.subprocess.check_output", return_value=b"proj-1\n"
        ) as check_out:
            out = runtime._safe_gcloud_subprocess(
                ("gcloud.cmd", "config", "get-value", "project")
            )
        assert out == b"proj-1\n"
        call_kwargs = check_out.call_args.kwargs
        assert call_kwargs["stdin"] is subprocess.DEVNULL
        assert call_kwargs["stderr"] is subprocess.DEVNULL
        assert call_kwargs["timeout"] == 5
        if os.name == "nt":
            assert call_kwargs["creationflags"] == getattr(
                subprocess, "CREATE_NO_WINDOW", 0
            )

    @pytest.mark.asyncio
    async def test_list_runtime_specs_sorts_by_hardware_tier(self):
        unsorted_specs = [
            {"eligible": True, "key": {"accelerator": "NONE", "shape": "SHAPE_STANDARD", "variant": "VARIANT_CPU"}},
            {"eligible": True, "key": {"accelerator": "NONE", "shape": "SHAPE_HIGHMEM", "variant": "VARIANT_CPU"}},
            {"eligible": True, "key": {"accelerator": "A100", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}},
            {"eligible": True, "key": {"accelerator": "T4", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}},
            {"eligible": True, "key": {"accelerator": "A100", "shape": "SHAPE_HIGHMEM", "variant": "VARIANT_GPU"}},
            {"eligible": True, "key": {"accelerator": "G4", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}},
            {"key": {"accelerator": "H100", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}},
            {"eligible": True, "key": {"accelerator": "L4", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}},
            {"eligible": True, "key": {"accelerator": "T4", "shape": "SHAPE_HIGHMEM", "variant": "VARIANT_GPU"}},
            {"eligible": True, "key": {"accelerator": "V5E1", "shape": "SHAPE_STANDARD", "variant": "VARIANT_TPU"}},
            {"eligible": True, "key": {"accelerator": "V6E1", "shape": "SHAPE_STANDARD", "variant": "VARIANT_TPU"}},
        ]
        fake_api = Mock(spec=runtime.ColabApiClient)
        fake_api.call_tool = Mock(
            return_value={
                "ok": True,
                "data": {"runtimeSpecs": unsorted_specs},
                "text": json.dumps({"runtimeSpecs": unsorted_specs}),
            }
        )
        m = FastMCP("RuntimeSpecsSortTest")
        runtime.register_runtime_tools(m, api_client=fake_api)

        async with Client(m) as client:
            res = await client.call_tool("list_colab_runtime_specs", {})

        specs = res.structured_content["data"]["runtimeSpecs"]
        order = [
            (s["key"]["accelerator"], s["key"]["shape"]) for s in specs
        ]
        assert order == [
            ("H100", "SHAPE_STANDARD"),
            ("G4", "SHAPE_STANDARD"),
            ("A100", "SHAPE_HIGHMEM"),
            ("A100", "SHAPE_STANDARD"),
            ("L4", "SHAPE_STANDARD"),
            ("T4", "SHAPE_HIGHMEM"),
            ("T4", "SHAPE_STANDARD"),
            ("V6E1", "SHAPE_STANDARD"),
            ("V5E1", "SHAPE_STANDARD"),
            ("NONE", "SHAPE_HIGHMEM"),
            ("NONE", "SHAPE_STANDARD"),
        ]
        assert "eligible" not in specs[0]
        assert specs[1]["eligible"] is True
        text_specs = json.loads(res.content[0].text)["runtimeSpecs"]
        assert [(s["key"]["accelerator"], s["key"]["shape"]) for s in text_specs] == order

    @pytest.mark.asyncio
    async def test_get_runtime_redacts_token_and_caches_internally(self):
        fake_session = Mock()

        def fake_post(url, headers=None, json=None, timeout=None):
            del url, headers, timeout
            if json["method"] == "initialize":
                return _FakeHttpResponse(
                    200,
                    '{"jsonrpc":"2.0","id":"1","result":{"protocolVersion":"2025-06-18"}}',
                )
            if json["method"] == "notifications/initialized":
                return _FakeHttpResponse(202, "")
            if json["method"] == "tools/call":
                assert json["params"]["name"] == "get_runtime"
                payload = {
                    "jsonrpc": "2.0",
                    "id": json["id"],
                    "result": {
                        "structuredContent": {
                            "name": "runtimes/rt-42",
                            "connectionInfo": {
                                "url": "https://rt-42.colab.example/",
                                "token": "secret-proxy-tok",
                                "expireTime": "2099-01-01T00:00:00Z",
                            },
                        },
                        "content": [{"type": "text", "text": "ok"}],
                    },
                }
                return _FakeHttpResponse(200, globals()["json"].dumps(payload))
            raise AssertionError(json["method"])

        fake_session.post = Mock(side_effect=fake_post)
        fake_creds = SimpleNamespace(
            valid=True, token="adc-secret", quota_project_id="proj-1", refresh=Mock()
        )

        with patch("colab_mcp.runtime.google.auth.default", return_value=(fake_creds, "proj-1")):
            api = runtime.ColabApiClient(session=fake_session)
            m = FastMCP("RuntimeGetTest")
            runtime.register_runtime_tools(m, api_client=api)
            async with Client(m) as client:
                res = await client.call_tool("get_colab_runtime", {"name": "rt-42"})

        assert res.structured_content["ok"] is True
        assert "secret-proxy-tok" not in json.dumps(res.structured_content)
        assert res.structured_content["data"]["connectionInfo"]["hasToken"] is True
        url, tok = api.get_runtime_connection("runtimes/rt-42")
        assert url == "https://rt-42.colab.example"
        assert tok == "secret-proxy-tok"

    @pytest.mark.asyncio
    async def test_headless_session_and_execute_code_tools(self):
        fake_session = Mock()

        def fake_post(url, headers=None, json=None, timeout=None):
            del url, headers, timeout
            if json["method"] == "initialize":
                return _FakeHttpResponse(
                    200,
                    '{"jsonrpc":"2.0","id":"1","result":{"protocolVersion":"2025-06-18"}}',
                )
            if json["method"] == "notifications/initialized":
                return _FakeHttpResponse(202, "")
            if json["method"] == "tools/call":
                tool = json["params"]["name"]
                args = json["params"]["arguments"]
                if tool == "create_session":
                    sc = {"name": f"{args['parent']}/sessions/s-1"}
                elif tool == "list_sessions":
                    sc = {"sessions": [{"name": f"{args['parent']}/sessions/s-1"}]}
                elif tool == "delete_session":
                    sc = {}
                elif tool == "execute_code":
                    assert "session" in args and "runtime" not in args
                    assert "executionId" in args
                    sc = {
                        "session": args["session"],
                        "stdout": "CUDA: True\n",
                        "stderr": "",
                        "result": "42",
                        "outputTruncated": False,
                    }
                else:
                    raise AssertionError(tool)
                payload = {
                    "jsonrpc": "2.0",
                    "id": json["id"],
                    "result": {
                        "structuredContent": sc,
                        "content": [{"type": "text", "text": globals()["json"].dumps(sc)}],
                    },
                }
                return _FakeHttpResponse(200, globals()["json"].dumps(payload))
            raise AssertionError(json["method"])

        fake_session.post = Mock(side_effect=fake_post)
        fake_creds = SimpleNamespace(
            valid=True, token="adc-secret", quota_project_id="proj-1", refresh=Mock()
        )

        with patch("colab_mcp.runtime.google.auth.default", return_value=(fake_creds, "proj-1")):
            api = runtime.ColabApiClient(session=fake_session)
            m = FastMCP("HeadlessExecTest")
            runtime.register_runtime_tools(m, api_client=api)
            async with Client(m) as client:
                c_res = await client.call_tool(
                    "create_colab_session", {"runtime_name": "rt-1", "session_id": "s-1"}
                )
                assert c_res.structured_content["data"]["name"] == "runtimes/rt-1/sessions/s-1"

                l_res = await client.call_tool("list_colab_sessions", {"runtime_name": "rt-1"})
                assert len(l_res.structured_content["data"]["sessions"]) == 1

                e_res = await client.call_tool(
                    "execute_colab_code",
                    {"code": "print('hi')", "session_name": "runtimes/rt-1/sessions/s-1"},
                )
                assert e_res.structured_content["ok"] is True
                assert "CUDA: True" in e_res.structured_content["stdout"]
                assert e_res.structured_content["result"] == "42"
                assert e_res.structured_content["execution_id"]

                bad_res = await client.call_tool(
                    "execute_colab_code",
                    {
                        "code": "print(1)",
                        "runtime_name": "runtimes/rt-1",
                        "session_name": "runtimes/rt-2/sessions/s-2",
                    },
                )
                assert bad_res.structured_content["ok"] is False
                assert bad_res.structured_content["error_code"] == "INVALID_INPUT"

                d_res = await client.call_tool(
                    "delete_colab_session", {"session_name": "runtimes/rt-1/sessions/s-1"}
                )
                assert d_res.structured_content["ok"] is True

    def test_connection_cache_refreshes_near_expiry_and_on_404(self):
        fake_session = Mock()
        get_rt_calls = 0

        def fake_post(url, headers=None, json=None, timeout=None):
            nonlocal get_rt_calls
            del url, headers, timeout
            if json["method"] == "initialize":
                return _FakeHttpResponse(
                    200,
                    '{"jsonrpc":"2.0","id":"1","result":{"protocolVersion":"2025-06-18"}}',
                )
            if json["method"] == "notifications/initialized":
                return _FakeHttpResponse(202, "")
            if json["method"] == "tools/call":
                get_rt_calls += 1
                tok = f"tok-{get_rt_calls}"
                payload = {
                    "jsonrpc": "2.0",
                    "id": json["id"],
                    "result": {
                        "structuredContent": {
                            "name": "runtimes/rt-7",
                            "connectionInfo": {
                                "url": "https://rt-7.colab.example",
                                "token": tok,
                                "expireTime": "2099-01-01T00:00:00Z",
                            },
                        },
                        "content": [{"type": "text", "text": "ok"}],
                    },
                }
                return _FakeHttpResponse(200, globals()["json"].dumps(payload))
            raise AssertionError(json["method"])

        http_reqs: list[str] = []

        def fake_request(method, url, headers=None, json=None, params=None, stream=False, timeout=None):
            del method, url, json, params, stream, timeout
            tok = headers["X-Colab-Runtime-Proxy-Token"]
            http_reqs.append(tok)
            if tok == "tok-1":
                return _FakeHttpResponse(404, "expired")
            return _FakeHttpResponse(
                200,
                globals()["json"].dumps({"type": "directory", "content": []}),
            )

        fake_session.post = Mock(side_effect=fake_post)
        fake_session.request = Mock(side_effect=fake_request)
        fake_creds = SimpleNamespace(
            valid=True, token="adc-secret", quota_project_id="proj-1", refresh=Mock()
        )

        with patch("colab_mcp.runtime.google.auth.default", return_value=(fake_creds, "proj-1")):
            api = runtime.ColabApiClient(session=fake_session)
            # Pre-seed near-expiry token -> should trigger get_runtime -> tok-1 -> HTTP 404 -> force_refresh -> tok-2
            api._runtime_conn_cache["runtimes/rt-7"] = {
                "url": "https://rt-7.colab.example",
                "token": "stale-tok",
                "expires_at": time.time() + 10,
            }
            entries = api.runtime_list_files("rt-7", "/content")

        assert entries == []
        assert get_rt_calls == 2
        assert http_reqs == ["tok-1", "tok-2"]

    def test_runtime_http_upload_download_and_list(self, monkeypatch):
        monkeypatch.setattr(runtime, "HEADLESS_CHUNK_BYTES", 8)
        fake_session = Mock()
        stored: dict[str, bytes] = {}
        put_chunks: list[dict] = []

        def fake_request(method, url, headers=None, json=None, params=None, stream=False, timeout=None):
            del params, timeout
            assert headers["X-Colab-Runtime-Proxy-Token"] == "live-tok"
            if method == "GET" and "/api/contents/content/sub/blob.bin" in url:
                return _FakeHttpResponse(404, "not found")
            if method == "GET" and "/api/contents/content/sub" in url:
                return _FakeHttpResponse(
                    200,
                    globals()["json"].dumps(
                        {
                            "type": "directory",
                            "content": [
                                {"name": "blob.bin", "path": "content/sub/blob.bin", "type": "file", "size": 18}
                            ],
                        }
                    ),
                )
            if method == "PUT" and url.endswith("/api/contents/content/sub"):
                assert json == {"type": "directory"}
                return _FakeHttpResponse(201, "{}")
            if method == "PUT" and url.endswith("/api/contents/content/sub/blob.bin"):
                put_chunks.append(json)
                raw = __import__("base64").b64decode(json["content"])
                stored["blob.bin"] = stored.get("blob.bin", b"") + raw
                return _FakeHttpResponse(200, "{}")
            if method == "GET" and url.endswith("/files/content/sub/blob.bin"):
                data = stored["blob.bin"]
                resp = _FakeHttpResponse(200, "")
                resp.iter_content = lambda chunk_size=65536: iter([data[:10], data[10:]])
                resp.close = Mock()
                return resp
            raise AssertionError(f"Unexpected {method} {url}")

        fake_session.request = Mock(side_effect=fake_request)
        api = runtime.ColabApiClient(session=fake_session)
        api._runtime_conn_cache["runtimes/rt-8"] = {
            "url": "https://rt-8.colab.example",
            "token": "live-tok",
            "expires_at": time.time() + 3600,
        }

        payload = b"0123456789ABCDEFGH"  # 18 bytes -> chunks 8, 8, 2 (chunk=1, 2, -1)
        up = api.runtime_upload_bytes("rt-8", "/content/sub/blob.bin", payload, overwrite=False)
        assert up["size"] == 18
        assert [c["chunk"] for c in put_chunks] == [1, 2, -1]

        down = api.runtime_download_bytes("rt-8", "/content/sub/blob.bin", max_bytes=100)
        assert down == payload

        with pytest.raises(runtime.ColabApiError, match="max_bytes"):
            api.runtime_download_bytes("rt-8", "/content/sub/blob.bin", max_bytes=5)

        listing = api.runtime_list_files("rt-8", "/content/sub")
        assert listing[0]["path"] == "/content/sub/blob.bin"
