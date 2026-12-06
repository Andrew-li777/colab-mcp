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

"""Helpers for validating Colab notebook URLs and building connection targets."""

from __future__ import annotations

from dataclasses import dataclass
import secrets
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from colab_mcp.websocket_server import COLAB, COLAB_ALT_DOMAIN, SCRATCH_PATH


class InvalidNotebookUrl(ValueError):
    """Raised when a URL is not a supported Google Colab HTTPS URL."""


_ALLOWED_HOSTS = {
    urlparse(COLAB).hostname,
    urlparse(COLAB_ALT_DOMAIN).hostname,
}
_SENSITIVE_QUERY_KEYS = {
    "p",
    "mcpport",
    "mcpnonce",
    "mcpproxyport",
    "mcpproxytoken",
    "token",
    "access_token",
    "authorization",
}


@dataclass(frozen=True)
class ColabConnectionInfo:
    """Browser and manual attach coordinates for a Colab WebSocket session."""

    notebook_url: str
    url: str
    manual_token: str
    port: int
    nonce: str


def normalize_notebook_url(notebook_url: str | None) -> str:
    """Validate and normalize a Colab notebook URL, defaulting to empty.ipynb."""
    raw = (notebook_url or "").strip()
    if not raw:
        return f"{COLAB}{SCRATCH_PATH}"

    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https" or parsed.hostname not in _ALLOWED_HOSTS:
        raise InvalidNotebookUrl(
            "Only HTTPS URLs on colab.research.google.com or colab.google.com are allowed."
        )

    cleaned_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _SENSITIVE_QUERY_KEYS
    ]
    path = parsed.path or "/"
    return urlunparse(
        (
            "https",
            parsed.netloc,
            path,
            parsed.params,
            urlencode(cleaned_query, doseq=True),
            "",
        )
    )


def build_connection_info(
    token: str,
    port: int,
    notebook_url: str | None = None,
) -> ColabConnectionInfo:
    """Construct fragment-authenticated browser URL and manual attach token."""
    normalized = normalize_notebook_url(notebook_url)
    nonce = secrets.token_urlsafe(8)
    fragment = f"mcpProxyToken={token}&mcpProxyPort={port}"
    return ColabConnectionInfo(
        notebook_url=normalized,
        url=f"{normalized}#{fragment}",
        manual_token=f"{token}&{port}",
        port=port,
        nonce=nonce,
    )
