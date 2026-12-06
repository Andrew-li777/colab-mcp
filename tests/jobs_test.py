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

import pytest
from fastmcp import Client, FastMCP
from unittest.mock import AsyncMock, patch

from colab_mcp import jobs


class TestJobValidation:
    def test_valid_job_names(self):
        assert jobs.validate_job_name("train_epoch-1.v2") == "train_epoch-1.v2"

    @pytest.mark.parametrize("bad_name", ["", "../bad", "a/b", "job with space", "-lead"])
    def test_invalid_job_names(self, bad_name):
        with pytest.raises(ValueError, match="Job name must match"):
            jobs.validate_job_name(bad_name)


class TestJobTools:
    @pytest.mark.asyncio
    async def test_start_poll_stop_list_lifecycle(self):
        m = FastMCP("JobsTest")
        jobs.register_job_tools(m, None)

        responses = iter(
            [
                {
                    "ok": True,
                    "name": "train",
                    "pid": 12345,
                    "cwd": "/content",
                    "log_path": "/content/.colab_mcp_jobs/train.log",
                    "status": "running",
                },
                {
                    "ok": True,
                    "name": "train",
                    "pid": 12345,
                    "status": "running",
                    "exit_code": None,
                    "log_path": "/content/.colab_mcp_jobs/train.log",
                    "log_tail": "epoch 1/10\n",
                },
                {
                    "ok": True,
                    "jobs": [
                        {
                            "name": "train",
                            "pid": 12345,
                            "cwd": "/content",
                            "command": "python train.py",
                            "log_path": "/content/.colab_mcp_jobs/train.log",
                            "status": "running",
                            "exit_code": None,
                        }
                    ],
                },
                {
                    "ok": True,
                    "name": "train",
                    "pid": 12345,
                    "signal": "SIGTERM",
                    "signaled": True,
                    "status": "stopped",
                },
            ]
        )

        async def fake_ephemeral(_session_mcp, _code):
            return next(responses)

        with patch("colab_mcp.jobs.run_ephemeral_python", side_effect=fake_ephemeral):
            async with Client(m) as client:
                start_res = await client.call_tool(
                    "start_colab_job",
                    {"name": "train", "command": "python train.py"},
                )
                assert start_res.structured_content["ok"] is True
                assert start_res.structured_content["pid"] == 12345

                poll_res = await client.call_tool(
                    "poll_colab_job", {"name": "train", "tail_lines": 20}
                )
                assert poll_res.structured_content["status"] == "running"
                assert "epoch 1/10" in poll_res.structured_content["log_tail"]

                list_res = await client.call_tool("list_colab_jobs", {})
                assert len(list_res.structured_content["jobs"]) == 1

                stop_res = await client.call_tool(
                    "stop_colab_job", {"name": "train", "force": False}
                )
                assert stop_res.structured_content["status"] == "stopped"

    @pytest.mark.asyncio
    async def test_rejects_bad_cwd_before_remote_exec(self):
        m = FastMCP("JobsBadCwd")
        jobs.register_job_tools(m, None)
        with patch("colab_mcp.jobs.run_ephemeral_python", AsyncMock()) as mock_exec:
            async with Client(m) as client:
                res = await client.call_tool(
                    "start_colab_job",
                    {"name": "bad", "command": "ls", "cwd": "/etc"},
                )
                assert res.structured_content["ok"] is False
                assert "inside /content" in res.structured_content["error"]
            mock_exec.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_headless_runtime_jobs_lifecycle(self):
        import json as _json
        from unittest.mock import Mock
        from colab_mcp import files, runtime

        fake_api = Mock(spec=runtime.ColabApiClient)
        fake_api.call_tool = Mock(
            return_value={
                "ok": True,
                "data": {"name": "runtimes/rt-9/sessions/colab-mcp-jobs"},
            }
        )
        fake_api.execute_runtime_code = Mock(
            side_effect=[
                {
                    "ok": True,
                    "stdout": files.MARKER_PREFIX
                    + _json.dumps(
                        {
                            "ok": True,
                            "name": "train",
                            "pid": 888,
                            "cwd": "/content",
                            "log_path": "/content/.colab_mcp_jobs/train.log",
                            "status": "running",
                        }
                    ),
                },
                {
                    "ok": True,
                    "stdout": files.MARKER_PREFIX
                    + _json.dumps(
                        {
                            "ok": True,
                            "jobs": [
                                {
                                    "name": "train",
                                    "pid": 888,
                                    "cwd": "/content",
                                    "command": "python train.py",
                                    "log_path": "/content/.colab_mcp_jobs/train.log",
                                    "status": "running",
                                    "exit_code": None,
                                }
                            ],
                        }
                    ),
                },
            ]
        )

        m = FastMCP("HeadlessJobsTest")
        jobs.register_job_tools(m, None, api_client=fake_api)

        with patch("colab_mcp.jobs.run_ephemeral_python", AsyncMock()) as browser_exec:
            async with Client(m) as client:
                s_res = await client.call_tool(
                    "start_colab_job",
                    {
                        "name": "train",
                        "command": "python train.py",
                        "runtime_name": "runtimes/rt-9",
                    },
                )
                assert s_res.structured_content["ok"] is True
                assert s_res.structured_content["pid"] == 888

                l_res = await client.call_tool(
                    "list_colab_jobs", {"runtime_name": "runtimes/rt-9"}
                )
                assert len(l_res.structured_content["jobs"]) == 1
            browser_exec.assert_not_awaited()
