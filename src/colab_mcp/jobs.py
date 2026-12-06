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

"""Non-blocking background job management for long-running Colab tasks."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from fastmcp import FastMCP
from fastmcp.tools.tool import ToolResult
from mcp.types import TextContent

from colab_mcp.files import (
    MARKER_PREFIX,
    _parse_marker_json,
    run_ephemeral_python,
    validate_remote_path,
)
from colab_mcp.panel import MAX_OUTPUT_CHARS, _truncate
from colab_mcp.runtime import (
    ColabApiClient,
    ColabApiError,
    _normalize_runtime_name,
)
from colab_mcp.session import ColabSessionProxy

JOBS_DIR = "/content/.colab_mcp_jobs"
JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_job_name(name: str) -> str:
    """Validate job identifier used for filenames under JOBS_DIR."""
    cleaned = (name or "").strip()
    if not JOB_NAME_RE.match(cleaned):
        raise ValueError(
            "Job name must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ (letters, digits, '.', '_', '-')."
        )
    return cleaned


def _result(payload: dict[str, Any], message: str) -> ToolResult:
    return ToolResult(
        content=[TextContent(type="text", text=message)],
        structured_content=payload,
    )


def register_job_tools(
    mcp: FastMCP,
    session_mcp: ColabSessionProxy | None,
    api_client: ColabApiClient | None = None,
    registry: Any | None = None,
) -> None:
    """Register non-blocking Colab background job tools (browser or headless runtime)."""
    if getattr(mcp, "_colab_jobs_registered", False):
        return
    setattr(mcp, "_colab_jobs_registered", True)

    def _get_api_client() -> ColabApiClient:
        return api_client if api_client is not None else ColabApiClient()

    def _run_headless_sync(runtime_name: str, code: str) -> dict[str, Any]:
        client = _get_api_client()
        rt_name = _normalize_runtime_name(runtime_name)
        sess_res = client.call_tool(
            "create_session",
            {"parent": rt_name, "sessionId": "colab-mcp-jobs"},
        )
        sess_data = sess_res.get("data") if isinstance(sess_res, dict) else None
        session_full = (
            sess_data.get("name")
            if isinstance(sess_data, dict) and sess_data.get("name")
            else f"{rt_name}/sessions/colab-mcp-jobs"
        )
        exec_res = client.execute_runtime_code(
            code, session_name=session_full, timeout_seconds=120
        )
        combined = "\n".join(
            part
            for part in (
                exec_res.get("stdout") or "",
                exec_res.get("stderr") or "",
            )
            if part
        ).strip()
        parsed = _parse_marker_json(combined)
        if not parsed.get("ok") and exec_res.get("execution_error"):
            return {"ok": False, "error": exec_res["text"]}
        return parsed

    async def _exec_job_python(
        code: str,
        *,
        runtime_name: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        rt_clean = (runtime_name or "").strip()
        if rt_clean:
            try:
                return await asyncio.to_thread(_run_headless_sync, rt_clean, code)
            except ColabApiError as exc:
                return exc.to_payload()
        if session_id is not None or registry is not None:
            return await run_ephemeral_python(
                session_mcp, code, registry=registry, session_id=session_id
            )
        return await run_ephemeral_python(session_mcp, code)

    @mcp.tool(
        name="start_colab_job",
        description=(
            "Start a detached long-running shell command in Google Colab without "
            "blocking the MCP call. Writes logs to /content/.colab_mcp_jobs/<name>.log. "
            "Pass runtime_name to run directly on a cloud runtime without a browser tab."
        ),
    )
    async def start_colab_job(
        name: str,
        command: str,
        cwd: str = "/content",
        runtime_name: str | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        try:
            job_name = validate_job_name(name)
            if not command or not command.strip():
                raise ValueError("command must not be empty.")
            work_dir = str(validate_remote_path(cwd))
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        code = f"""
import json, os, subprocess, sys, time

jobs_dir = {json.dumps(JOBS_DIR)}
name = {json.dumps(job_name)}
cmd = {json.dumps(command)}
cwd = {json.dumps(work_dir)}
pid_file = os.path.join(jobs_dir, f"{{name}}.pid")
exit_file = os.path.join(jobs_dir, f"{{name}}.exit")
log_file = os.path.join(jobs_dir, f"{{name}}.log")
meta_file = os.path.join(jobs_dir, f"{{name}}.meta.json")
runner_file = os.path.join(jobs_dir, f"{{name}}.runner.py")

def _alive(p):
    try:
        os.kill(p, 0)
        stat_p = f"/proc/{{p}}/stat"
        if os.path.exists(stat_p):
            st = open(stat_p).read().split()
            if len(st) > 2 and st[2] == "Z":
                return False
        return True
    except OSError:
        return False

try:
    os.makedirs(jobs_dir, exist_ok=True)
    os.makedirs(cwd, exist_ok=True)
    if os.path.exists(pid_file) and not os.path.exists(exit_file):
        try:
            old_pid = int(open(pid_file).read().strip())
            if _alive(old_pid):
                print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": f"Job '{{name}}' is already running (pid={{old_pid}})."}}))
                raise SystemExit(0)
        except ValueError:
            pass
    for p in (exit_file,):
        if os.path.exists(p):
            os.remove(p)

    runner_src = (
        "import os, subprocess, sys\\n"
        f"proc = subprocess.Popen({{cmd!r}}, shell=True, cwd={{cwd!r}}, executable='/bin/bash')\\n"
        "rc = proc.wait()\\n"
        f"with open({{exit_file!r}}, 'w', encoding='utf-8') as ef:\\n"
        "    ef.write(str(rc))\\n"
    )
    with open(runner_file, "w", encoding="utf-8") as rf:
        rf.write(runner_src)

    lf = open(log_file, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, runner_file],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    lf.close()
    with open(pid_file, "w", encoding="utf-8") as pf:
        pf.write(str(proc.pid))
    meta = {{
        "name": name,
        "pid": proc.pid,
        "cwd": cwd,
        "command": cmd,
        "log_path": log_file,
        "started_at": time.time(),
    }}
    with open(meta_file, "w", encoding="utf-8") as mf:
        json.dump(meta, mf)
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": True, "name": name, "pid": proc.pid, "cwd": cwd, "log_path": log_file, "status": "running"}}))
except SystemExit:
    pass
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
        try:
            res = await _exec_job_python(
                code, runtime_name=runtime_name, session_id=session_id
            )
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        if not res.get("ok"):
            return _result(res, res.get("error", "Failed to start job."))
        return _result(
            res,
            f"Started Colab job '{res['name']}' (pid={res['pid']}, log={res['log_path']}).",
        )

    @mcp.tool(
        name="poll_colab_job",
        description=(
            "Check status, exit code, and trailing log lines of a Colab background job. "
            "Pass runtime_name to query a cloud runtime without a browser tab."
        ),
    )
    async def poll_colab_job(
        name: str,
        tail_lines: int = 80,
        runtime_name: str | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        try:
            job_name = validate_job_name(name)
            n_lines = max(1, min(int(tail_lines), 500))
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        code = f"""
import json, os
jobs_dir = {json.dumps(JOBS_DIR)}
name = {json.dumps(job_name)}
tail_n = {n_lines}
pid_file = os.path.join(jobs_dir, f"{{name}}.pid")
exit_file = os.path.join(jobs_dir, f"{{name}}.exit")
log_file = os.path.join(jobs_dir, f"{{name}}.log")
meta_file = os.path.join(jobs_dir, f"{{name}}.meta.json")

def _alive(p):
    try:
        os.kill(p, 0)
        stat_p = f"/proc/{{p}}/stat"
        if os.path.exists(stat_p):
            st = open(stat_p).read().split()
            if len(st) > 2 and st[2] == "Z":
                return False
        return True
    except OSError:
        return False

try:
    if not os.path.exists(meta_file) and not os.path.exists(pid_file):
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": f"Job '{{name}}' not found."}}))
    else:
        pid = None
        if os.path.exists(pid_file):
            try:
                pid = int(open(pid_file).read().strip())
            except ValueError:
                pid = None
        exit_code = None
        if os.path.exists(exit_file):
            try:
                exit_code = int(open(exit_file).read().strip())
            except ValueError:
                exit_code = None
        if exit_code is not None:
            status = "completed" if exit_code == 0 else "failed"
        elif pid is not None and _alive(pid):
            status = "running"
        else:
            status = "failed"
        log_tail = ""
        if os.path.exists(log_file):
            with open(log_file, "r", encoding="utf-8", errors="replace") as lf:
                lines = lf.readlines()
            log_tail = "".join(lines[-tail_n:])
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{
            "ok": True,
            "name": name,
            "pid": pid,
            "status": status,
            "exit_code": exit_code,
            "log_path": log_file,
            "log_tail": log_tail,
        }}))
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
        try:
            res = await _exec_job_python(
                code, runtime_name=runtime_name, session_id=session_id
            )
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        if not res.get("ok"):
            return _result(res, res.get("error", "Failed to poll job."))
        res["log_tail"] = _truncate(str(res.get("log_tail", "")), MAX_OUTPUT_CHARS)
        summary = (
            f"Job '{res['name']}': status={res['status']}, "
            f"pid={res.get('pid')}, exit_code={res.get('exit_code')}\n"
            f"{res['log_tail']}"
        ).strip()
        return _result(res, summary)

    @mcp.tool(
        name="stop_colab_job",
        description=(
            "Stop a running Colab background job by sending SIGTERM (or SIGKILL when force=true). "
            "Pass runtime_name for headless cloud runtimes."
        ),
    )
    async def stop_colab_job(
        name: str,
        force: bool = False,
        runtime_name: str | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        try:
            job_name = validate_job_name(name)
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        code = f"""
import json, os, signal
jobs_dir = {json.dumps(JOBS_DIR)}
name = {json.dumps(job_name)}
force = {repr(bool(force))}
pid_file = os.path.join(jobs_dir, f"{{name}}.pid")
exit_file = os.path.join(jobs_dir, f"{{name}}.exit")
sig = signal.SIGKILL if force else signal.SIGTERM

try:
    if not os.path.exists(pid_file):
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": f"Job '{{name}}' not found."}}))
    else:
        pid = int(open(pid_file).read().strip())
        signaled = False
        try:
            os.killpg(pid, sig)
            signaled = True
        except OSError:
            try:
                os.kill(pid, sig)
                signaled = True
            except OSError:
                signaled = False
        if not os.path.exists(exit_file):
            with open(exit_file, "w", encoding="utf-8") as ef:
                ef.write("-15" if not force else "-9")
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{
            "ok": True,
            "name": name,
            "pid": pid,
            "signal": sig.name,
            "signaled": signaled,
            "status": "stopped",
        }}))
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
        try:
            res = await _exec_job_python(
                code, runtime_name=runtime_name, session_id=session_id
            )
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        if not res.get("ok"):
            return _result(res, res.get("error", "Failed to stop job."))
        return _result(
            res,
            f"Sent {res['signal']} to job '{res['name']}' (pid={res['pid']}).",
        )

    @mcp.tool(
        name="list_colab_jobs",
        description=(
            "List tracked background jobs under /content/.colab_mcp_jobs/. "
            "Pass runtime_name to inspect a headless cloud runtime without a browser tab."
        ),
    )
    async def list_colab_jobs(
        runtime_name: str | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        code = f"""
import glob, json, os
jobs_dir = {json.dumps(JOBS_DIR)}

def _alive(p):
    try:
        os.kill(p, 0)
        stat_p = f"/proc/{{p}}/stat"
        if os.path.exists(stat_p):
            st = open(stat_p).read().split()
            if len(st) > 2 and st[2] == "Z":
                return False
        return True
    except OSError:
        return False

try:
    jobs = []
    if os.path.isdir(jobs_dir):
        for mf in sorted(glob.glob(os.path.join(jobs_dir, "*.meta.json"))):
            meta = json.load(open(mf, encoding="utf-8"))
            name = meta["name"]
            pid = meta.get("pid")
            exit_file = os.path.join(jobs_dir, f"{{name}}.exit")
            exit_code = None
            if os.path.exists(exit_file):
                try:
                    exit_code = int(open(exit_file).read().strip())
                except ValueError:
                    pass
            if exit_code is not None:
                status = "completed" if exit_code == 0 else "failed"
            elif pid is not None and _alive(int(pid)):
                status = "running"
            else:
                status = "failed"
            jobs.append({{
                "name": name,
                "pid": pid,
                "cwd": meta.get("cwd"),
                "command": meta.get("command"),
                "log_path": meta.get("log_path"),
                "status": status,
                "exit_code": exit_code,
            }})
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": True, "jobs": jobs}}))
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
        try:
            res = await _exec_job_python(
                code, runtime_name=runtime_name, session_id=session_id
            )
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        if not res.get("ok"):
            return _result(res, res.get("error", "Failed to list jobs."))
        jobs = res.get("jobs", [])
        summary = (
            f"Found {len(jobs)} job(s): "
            + ", ".join(f"{j['name']}({j['status']})" for j in jobs)
            if jobs
            else "No Colab background jobs found."
        )
        return _result(res, summary)
