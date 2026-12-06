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

"""Safe host <-> Colab file transfers, ephemeral execution, and .ipynb sync."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any
import uuid

from fastmcp import FastMCP
from fastmcp.tools.tool import ToolResult
from mcp.types import TextContent

from colab_mcp.panel import (
    _extract_created_cell_id,
    _extract_tool_text,
    _format_outputs,
    _join_lines,
    _parse_cells_payload,
)
from colab_mcp.runtime import (
    HEADLESS_DEFAULT_MAX_BYTES,
    ColabApiClient,
    ColabApiError,
)
from colab_mcp.session import ColabSessionProxy

ALLOWED_DIRS_ENV = "COLAB_MCP_ALLOWED_DIRS"
RUNTIME_ROOT = PurePosixPath("/content")
CHUNK_RAW_BYTES = 48 * 1024
DEFAULT_MAX_BYTES = 20_000_000
MARKER_PREFIX = "__COLAB_MCP_JSON__:"


def get_allowed_host_roots() -> tuple[Path, ...]:
    """Return resolved host directories allowed for file transfer and .ipynb sync."""
    raw = os.environ.get(ALLOWED_DIRS_ENV, "")
    return tuple(
        Path(item.strip()).expanduser().resolve()
        for item in raw.split(os.pathsep)
        if item.strip()
    )


def validate_local_path(local_path: str, *, require_ipynb: bool = False) -> Path:
    """Validate that local_path is inside COLAB_MCP_ALLOWED_DIRS."""
    roots = get_allowed_host_roots()
    if not roots:
        raise ValueError(
            f"Host file operations are disabled; configure {ALLOWED_DIRS_ENV} first."
        )
    if not local_path or not local_path.strip():
        raise ValueError("local_path must not be empty.")
    resolved = Path(local_path).expanduser().resolve()
    if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
        raise ValueError(
            f"local_path '{resolved}' is outside allowed directories ({ALLOWED_DIRS_ENV})."
        )
    if require_ipynb and resolved.suffix.lower() != ".ipynb":
        raise ValueError(f"local_path '{resolved}' must end with .ipynb.")
    return resolved


def validate_remote_path(remote_path: str) -> PurePosixPath:
    """Validate and normalize a Colab container path confined under /content."""
    raw = (remote_path or "").replace("\\", "/").strip()
    if not raw:
        raise ValueError("remote_path must not be empty.")
    path = PurePosixPath(raw)
    if not path.is_absolute():
        path = RUNTIME_ROOT / path
    if ".." in path.parts:
        raise ValueError("remote_path must not contain '..'.")
    if path != RUNTIME_ROOT and RUNTIME_ROOT not in path.parents:
        raise ValueError(f"remote_path '{path}' must be inside {RUNTIME_ROOT}.")
    return path


def _require_connected_proxy(
    session_mcp: ColabSessionProxy | None,
    *,
    registry: Any | None = None,
    session_id: str | None = None,
):
    if registry is not None:
        slot = registry.resolve_slot(session_id)
        if (
            slot is None
            or slot.proxy_client is None
            or not slot.proxy_client.is_connected()
            or slot.proxy_client.proxy_mcp_client is None
        ):
            sid = slot.session_id if slot is not None else (session_id or "default")
            raise RuntimeError(
                f"Colab browser session '{sid}' is not connected (503 DISCONNECTED)."
            )
        return slot.proxy_client.proxy_mcp_client

    if session_id and session_id.strip() and session_id.strip() != "default":
        raise RuntimeError(
            f"Browser session '{session_id}' is unavailable (registry disabled)."
        )
    if (
        session_mcp is None
        or session_mcp.proxy_client is None
        or not session_mcp.proxy_client.is_connected()
        or session_mcp.proxy_client.proxy_mcp_client is None
    ):
        raise RuntimeError("Colab browser session is not connected (503 DISCONNECTED).")
    return session_mcp.proxy_client.proxy_mcp_client


def _parse_marker_json(raw_output: str) -> dict[str, Any]:
    """Extract JSON payload printed after MARKER_PREFIX from cell run output."""
    text = raw_output.strip()
    if text:
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "outputs" in parsed:
                text = _format_outputs(parsed["outputs"])
            elif isinstance(parsed, list):
                text = _format_outputs(parsed)
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith(MARKER_PREFIX):
            payload_str = stripped[len(MARKER_PREFIX) :]
            try:
                data = json.loads(payload_str)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError as exc:
                return {"ok": False, "error": f"Invalid marker JSON: {exc}"}
    return {
        "ok": False,
        "error": f"Missing marker output from Colab cell. Output preview: {text[:400]}",
    }


async def run_ephemeral_python(
    session_mcp: ColabSessionProxy | None,
    code: str,
    *,
    registry: Any | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Insert a temporary Python cell, execute it, parse JSON marker, and always delete it."""
    proxy_client = _require_connected_proxy(
        session_mcp, registry=registry, session_id=session_id
    )
    pre_res = await proxy_client.call_tool("get_cells", {"includeOutputs": False})
    total_count, _ = _parse_cells_payload(_extract_tool_text(pre_res))
    insert_index = total_count if total_count is not None else 0

    add_res = await proxy_client.call_tool(
        "add_code_cell",
        {"cellIndex": insert_index, "language": "python", "code": code},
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
        raise RuntimeError("Failed to create temporary helper cell in Colab.")

    try:
        run_res = await proxy_client.call_tool("run_code_cell", {"cellId": cell_id})
        return _parse_marker_json(_extract_tool_text(run_res))
    finally:
        with contextlib.suppress(Exception):
            await proxy_client.call_tool("delete_cell", {"cellId": cell_id})


def _write_bytes_atomically(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise


def _result(payload: dict[str, Any], message: str) -> ToolResult:
    return ToolResult(
        content=[TextContent(type="text", text=message)],
        structured_content=payload,
    )


def register_file_tools(
    mcp: FastMCP,
    session_mcp: ColabSessionProxy | None,
    api_client: ColabApiClient | None = None,
    registry: Any | None = None,
) -> None:
    """Register local <-> Colab file transfer, remote listing, and .ipynb sync tools."""
    if getattr(mcp, "_colab_files_registered", False):
        return
    setattr(mcp, "_colab_files_registered", True)

    def _get_api_client() -> ColabApiClient:
        return api_client if api_client is not None else ColabApiClient()

    @mcp.tool(
        name="upload_local_file",
        description=(
            "Upload a local file (inside COLAB_MCP_ALLOWED_DIRS) to Google Colab under "
            "/content with SHA-256 verification. Pass runtime_name for direct HTTP upload "
            "(up to 100 MB, no browser required), or omit it to use the connected browser session."
        ),
    )
    async def upload_local_file(
        local_path: str,
        remote_path: str = "",
        overwrite: bool = False,
        runtime_name: str | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        rt_clean = (runtime_name or "").strip()
        try:
            src = validate_local_path(local_path)
            if not src.is_file():
                raise ValueError(f"Local file does not exist: {src}")
            target = validate_remote_path(remote_path or f"/content/{src.name}")
            raw_bytes = src.read_bytes()
            max_limit = HEADLESS_DEFAULT_MAX_BYTES if rt_clean else DEFAULT_MAX_BYTES
            if len(raw_bytes) > max_limit:
                raise ValueError(
                    f"File size {len(raw_bytes)} exceeds limit {max_limit} bytes."
                )
            if not rt_clean:
                _require_connected_proxy(
                    session_mcp, registry=registry, session_id=session_id
                )
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        if rt_clean:
            try:
                res = await asyncio.to_thread(
                    _get_api_client().runtime_upload_bytes,
                    rt_clean,
                    str(target),
                    raw_bytes,
                    overwrite=overwrite,
                )
                payload = {
                    "ok": True,
                    "mode": "headless",
                    "runtime_name": rt_clean,
                    "local_path": str(src),
                    "remote_path": str(target),
                    "size": res["size"],
                    "sha256": res["sha256"],
                }
                return _result(
                    payload,
                    f"Uploaded (headless HTTP) {src} -> {target} ({payload['size']} bytes, sha256={payload['sha256'][:12]}...)",
                )
            except ColabApiError as exc:
                err = exc.to_payload()
                return _result(err, err["error"])
            except Exception as exc:
                err = {"ok": False, "error": str(exc)}
                return _result(err, err["error"])

        digest = hashlib.sha256(raw_bytes).hexdigest()
        tmp_remote = f"{target}.tmp.{uuid.uuid4().hex[:8]}"

        init_code = f"""
import json, os
target = {json.dumps(str(target))}
tmp_path = {json.dumps(tmp_remote)}
overwrite = {repr(bool(overwrite))}
try:
    if os.path.exists(target) and not overwrite:
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": f"Remote file already exists: {{target}}"}}))
    else:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(tmp_path, "wb"):
            pass
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": True}}))
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
        try:
            init_res = await run_ephemeral_python(
                session_mcp, init_code, registry=registry, session_id=session_id
            )
            if not init_res.get("ok"):
                return _result(init_res, init_res.get("error", "Upload init failed."))

            offset = 0
            while offset < len(raw_bytes):
                chunk = raw_bytes[offset : offset + CHUNK_RAW_BYTES]
                b64 = base64.b64encode(chunk).decode("ascii")
                chunk_code = f"""
import base64, json
try:
    with open({json.dumps(tmp_remote)}, "ab") as f:
        f.write(base64.b64decode({json.dumps(b64)}))
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": True}}))
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
                chunk_res = await run_ephemeral_python(
                    session_mcp, chunk_code, registry=registry, session_id=session_id
                )
                if not chunk_res.get("ok"):
                    raise RuntimeError(chunk_res.get("error", "Chunk upload failed."))
                offset += len(chunk)

            finalize_code = f"""
import hashlib, json, os
tmp_path = {json.dumps(tmp_remote)}
target = {json.dumps(str(target))}
expected = {json.dumps(digest)}
try:
    h = hashlib.sha256()
    size = 0
    with open(tmp_path, "rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
            size += len(blk)
    actual = h.hexdigest()
    if actual != expected:
        os.remove(tmp_path)
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": f"SHA-256 mismatch: expected {{expected}}, got {{actual}}"}}))
    else:
        os.replace(tmp_path, target)
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": True, "size": size, "sha256": actual}}))
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
            fin_res = await run_ephemeral_python(
                session_mcp, finalize_code, registry=registry, session_id=session_id
            )
            if not fin_res.get("ok"):
                return _result(fin_res, fin_res.get("error", "Finalize failed."))

            payload = {
                "ok": True,
                "mode": "browser",
                "local_path": str(src),
                "remote_path": str(target),
                "size": fin_res["size"],
                "sha256": fin_res["sha256"],
            }
            return _result(
                payload,
                f"Uploaded {src} -> {target} ({payload['size']} bytes, sha256={payload['sha256'][:12]}...)",
            )
        except Exception as exc:
            cleanup_code = f"""
import json, os
with __import__("contextlib").suppress(Exception):
    os.remove({json.dumps(tmp_remote)})
print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": True}}))
"""
            with contextlib.suppress(Exception):
                await run_ephemeral_python(
                    session_mcp, cleanup_code, registry=registry, session_id=session_id
                )
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

    @mcp.tool(
        name="download_colab_file",
        description=(
            "Download a file from Colab (/content/...) to a local path (inside "
            "COLAB_MCP_ALLOWED_DIRS) with SHA-256 verification. Pass runtime_name for direct "
            "HTTP download (up to 100 MB, no browser required), or omit for browser session."
        ),
    )
    async def download_colab_file(
        remote_path: str,
        local_path: str,
        overwrite: bool = False,
        max_bytes: int | None = None,
        runtime_name: str | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        rt_clean = (runtime_name or "").strip()
        max_allowed = HEADLESS_DEFAULT_MAX_BYTES if rt_clean else DEFAULT_MAX_BYTES
        effective_max = max_allowed if max_bytes is None else max_bytes
        try:
            src_remote = validate_remote_path(remote_path)
            dest = validate_local_path(local_path)
            if dest.exists() and not overwrite:
                raise ValueError(f"Local file already exists: {dest}")
            if effective_max <= 0 or effective_max > max_allowed:
                raise ValueError(
                    f"max_bytes must be between 1 and {max_allowed}."
                )
            if not rt_clean:
                _require_connected_proxy(
                    session_mcp, registry=registry, session_id=session_id
                )
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        if rt_clean:
            try:
                raw_bytes = await asyncio.to_thread(
                    _get_api_client().runtime_download_bytes,
                    rt_clean,
                    str(src_remote),
                    max_bytes=int(effective_max),
                )
                actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                _write_bytes_atomically(dest, raw_bytes)
                payload = {
                    "ok": True,
                    "mode": "headless",
                    "runtime_name": rt_clean,
                    "remote_path": str(src_remote),
                    "local_path": str(dest),
                    "size": len(raw_bytes),
                    "sha256": actual_sha,
                }
                return _result(
                    payload,
                    f"Downloaded (headless HTTP) {src_remote} -> {dest} ({payload['size']} bytes, sha256={actual_sha[:12]}...)",
                )
            except ColabApiError as exc:
                err = exc.to_payload()
                return _result(err, err["error"])
            except Exception as exc:
                err = {"ok": False, "error": str(exc)}
                return _result(err, err["error"])

        stat_code = f"""
import hashlib, json, os
target = {json.dumps(str(src_remote))}
max_bytes = {int(effective_max)}
try:
    if not os.path.isfile(target):
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": f"Remote file not found: {{target}}"}}))
    else:
        size = os.path.getsize(target)
        if size > max_bytes:
            print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": f"Remote file size {{size}} exceeds max_bytes {{max_bytes}}"}}))
        else:
            h = hashlib.sha256()
            with open(target, "rb") as f:
                for blk in iter(lambda: f.read(65536), b""):
                    h.update(blk)
            print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": True, "size": size, "sha256": h.hexdigest()}}))
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
        try:
            stat_res = await run_ephemeral_python(
                session_mcp, stat_code, registry=registry, session_id=session_id
            )
            if not stat_res.get("ok"):
                return _result(stat_res, stat_res.get("error", "Stat failed."))

            total_size = int(stat_res["size"])
            expected_sha = str(stat_res["sha256"])
            buf = bytearray()
            offset = 0
            while offset < total_size:
                read_code = f"""
import base64, json
try:
    with open({json.dumps(str(src_remote))}, "rb") as f:
        f.seek({offset})
        data = f.read({CHUNK_RAW_BYTES})
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": True, "b64": base64.b64encode(data).decode("ascii")}}))
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
                chunk_res = await run_ephemeral_python(
                    session_mcp, read_code, registry=registry, session_id=session_id
                )
                if not chunk_res.get("ok"):
                    return _result(
                        chunk_res, chunk_res.get("error", "Chunk download failed.")
                    )
                decoded = base64.b64decode(chunk_res["b64"])
                if not decoded:
                    break
                buf.extend(decoded)
                offset += len(decoded)

            actual_sha = hashlib.sha256(buf).hexdigest()
            if actual_sha != expected_sha:
                err = {
                    "ok": False,
                    "error": f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}",
                }
                return _result(err, err["error"])

            _write_bytes_atomically(dest, bytes(buf))
            payload = {
                "ok": True,
                "mode": "browser",
                "remote_path": str(src_remote),
                "local_path": str(dest),
                "size": len(buf),
                "sha256": actual_sha,
            }
            return _result(
                payload,
                f"Downloaded {src_remote} -> {dest} ({payload['size']} bytes, sha256={actual_sha[:12]}...)",
            )
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

    @mcp.tool(
        name="list_colab_files",
        description=(
            "List files and subdirectories under /content in Google Colab. Pass runtime_name "
            "for direct headless HTTP listing (no browser required), or omit for the browser session."
        ),
    )
    async def list_colab_files(
        remote_dir: str = "/content",
        runtime_name: str | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        rt_clean = (runtime_name or "").strip()
        try:
            target_dir = validate_remote_path(remote_dir or "/content")
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        if rt_clean:
            try:
                entries = await asyncio.to_thread(
                    _get_api_client().runtime_list_files, rt_clean, str(target_dir)
                )
                payload = {
                    "ok": True,
                    "mode": "headless",
                    "runtime_name": rt_clean,
                    "remote_dir": str(target_dir),
                    "files": entries,
                }
                summary = (
                    f"{target_dir}: " + ", ".join(e["name"] for e in entries[:30])
                    if entries
                    else f"{target_dir} is empty."
                )
                return _result(payload, summary)
            except ColabApiError as exc:
                err = exc.to_payload()
                return _result(err, err["error"])
            except Exception as exc:
                err = {"ok": False, "error": str(exc)}
                return _result(err, err["error"])

        ls_code = f"""
import json, os
target = {json.dumps(str(target_dir))}
try:
    if not os.path.isdir(target):
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": f"Remote directory not found: {{target}}"}}))
    else:
        items = []
        with os.scandir(target) as it:
            for ent in it:
                is_dir = ent.is_dir(follow_symlinks=False)
                size = None if is_dir else ent.stat(follow_symlinks=False).st_size
                items.append({{
                    "name": ent.name,
                    "path": os.path.join(target, ent.name).replace("\\\\", "/"),
                    "type": "directory" if is_dir else "file",
                    "size": size,
                }})
        items.sort(key=lambda x: (0 if x["type"] == "directory" else 1, x["name"]))
        print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": True, "files": items}}))
except Exception as exc:
    print({json.dumps(MARKER_PREFIX)} + json.dumps({{"ok": False, "error": str(exc)}}))
"""
        try:
            res = await run_ephemeral_python(
                session_mcp, ls_code, registry=registry, session_id=session_id
            )
            if not res.get("ok"):
                return _result(res, res.get("error", "Failed to list files."))
            entries = res.get("files", [])
            payload = {
                "ok": True,
                "mode": "browser",
                "remote_dir": str(target_dir),
                "files": entries,
            }
            summary = (
                f"{target_dir}: " + ", ".join(e["name"] for e in entries[:30])
                if entries
                else f"{target_dir} is empty."
            )
            return _result(payload, summary)
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

    @mcp.tool(
        name="sync_notebook_to_local",
        description=(
            "Export the currently connected (or specified session_id) Colab notebook as "
            "an .ipynb file to a local path inside COLAB_MCP_ALLOWED_DIRS."
        ),
    )
    async def sync_notebook_to_local(
        local_path: str,
        include_outputs: bool = True,
        session_id: str | None = None,
    ) -> ToolResult:
        try:
            dest = validate_local_path(local_path, require_ipynb=True)
            proxy_client = _require_connected_proxy(
                session_mcp, registry=registry, session_id=session_id
            )
            cells_res = await proxy_client.call_tool(
                "get_cells", {"includeOutputs": bool(include_outputs)}
            )
            raw_text = _extract_tool_text(cells_res)
            parsed = json.loads(raw_text) if raw_text.strip() else {}
            raw_cells = parsed.get("cells", []) if isinstance(parsed, dict) else []
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        nb_cells: list[dict[str, Any]] = []
        for idx, cell in enumerate(raw_cells):
            if not isinstance(cell, dict):
                continue
            cell_type = str(cell.get("cell_type", "code"))
            if cell_type not in ("code", "markdown", "raw"):
                cell_type = "code"
            source_text = _join_lines(cell.get("source"))
            nb_cell: dict[str, Any] = {
                "id": str(cell.get("id") or f"cell-{idx}"),
                "cell_type": cell_type,
                "metadata": {},
                "source": source_text.splitlines(keepends=True) if source_text else [],
            }
            if cell_type == "code":
                nb_cell["execution_count"] = None
                outputs = cell.get("outputs") if include_outputs else []
                nb_cell["outputs"] = outputs if isinstance(outputs, list) else []
            nb_cells.append(nb_cell)

        notebook_doc = {
            "cells": nb_cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        try:
            serialized = json.dumps(notebook_doc, ensure_ascii=False, indent=2).encode(
                "utf-8"
            )
            _write_bytes_atomically(dest, serialized)
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        payload = {
            "ok": True,
            "local_path": str(dest),
            "cell_count": len(nb_cells),
        }
        return _result(
            payload, f"Synced {len(nb_cells)} cells to {dest}."
        )

    @mcp.tool(
        name="load_local_notebook",
        description=(
            "Load cells from a local .ipynb file (inside COLAB_MCP_ALLOWED_DIRS) into "
            "the connected (or specified session_id) Google Colab notebook."
        ),
    )
    async def load_local_notebook(
        local_path: str,
        replace_existing: bool = False,
        session_id: str | None = None,
    ) -> ToolResult:
        try:
            src = validate_local_path(local_path, require_ipynb=True)
            if not src.is_file():
                raise ValueError(f"Notebook file not found: {src}")
            doc = json.loads(src.read_text(encoding="utf-8"))
            raw_cells = doc.get("cells") if isinstance(doc, dict) else None
            if not isinstance(raw_cells, list):
                raise ValueError("Invalid .ipynb format: missing 'cells' list.")
            proxy_client = _require_connected_proxy(
                session_mcp, registry=registry, session_id=session_id
            )
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])

        try:
            existing_res = await proxy_client.call_tool(
                "get_cells", {"includeOutputs": False}
            )
            total_existing, existing_cells = _parse_cells_payload(
                _extract_tool_text(existing_res)
            )
            insert_idx = 0
            if replace_existing:
                for existing in reversed(existing_cells):
                    if existing.get("id"):
                        await proxy_client.call_tool(
                            "delete_cell", {"cellId": existing["id"]}
                        )
            elif total_existing is not None:
                insert_idx = total_existing

            default_lang = (
                (doc.get("metadata") or {}).get("language_info", {}).get("name", "python")
                if isinstance(doc, dict)
                else "python"
            )
            if default_lang not in ("python", "r", "julia"):
                default_lang = "python"

            inserted = 0
            for cell in raw_cells:
                if not isinstance(cell, dict):
                    continue
                cell_type = str(cell.get("cell_type", "code"))
                content = _join_lines(cell.get("source"))
                if cell_type == "code":
                    await proxy_client.call_tool(
                        "add_code_cell",
                        {
                            "cellIndex": insert_idx,
                            "language": default_lang,
                            "code": content,
                        },
                    )
                else:
                    await proxy_client.call_tool(
                        "add_text_cell",
                        {"cellIndex": insert_idx, "content": content},
                    )
                insert_idx += 1
                inserted += 1

            payload = {
                "ok": True,
                "local_path": str(src),
                "inserted_cells": inserted,
                "replaced_existing": replace_existing,
            }
            return _result(
                payload, f"Loaded {inserted} cells from {src} into Colab."
            )
        except Exception as exc:
            err = {"ok": False, "error": str(exc)}
            return _result(err, err["error"])
