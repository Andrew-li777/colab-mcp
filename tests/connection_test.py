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

from colab_mcp import connection


class TestNormalizeNotebookUrl:
    def test_defaults_to_scratch_when_empty(self):
        assert (
            connection.normalize_notebook_url(None)
            == "https://colab.research.google.com/notebooks/empty.ipynb"
        )
        assert (
            connection.normalize_notebook_url("   ")
            == "https://colab.research.google.com/notebooks/empty.ipynb"
        )

    def test_accepts_allowed_hosts_and_strips_sensitive_params(self):
        cleaned = connection.normalize_notebook_url(
            "https://colab.research.google.com/drive/1abc?usp=sharing&mcpProxyToken=old&token=bad#mcpProxyPort=99"
        )
        assert cleaned == "https://colab.research.google.com/drive/1abc?usp=sharing"

        alt = connection.normalize_notebook_url("https://colab.google.com/github/a/b.ipynb")
        assert alt == "https://colab.google.com/github/a/b.ipynb"

    @pytest.mark.parametrize(
        "bad_url",
        [
            "http://colab.research.google.com/drive/1abc",
            "https://evil.example.com/drive/1abc",
            "javascript:alert(1)",
            "file:///C:/secret.txt",
        ],
    )
    def test_rejects_untrusted_urls(self, bad_url):
        with pytest.raises(connection.InvalidNotebookUrl):
            connection.normalize_notebook_url(bad_url)


class TestBuildConnectionInfo:
    def test_builds_url_and_manual_token(self):
        info = connection.build_connection_info(
            token="tok-123",
            port=8765,
            notebook_url="https://colab.research.google.com/drive/xyz#old=1",
        )
        assert info.notebook_url == "https://colab.research.google.com/drive/xyz"
        assert (
            info.url
            == "https://colab.research.google.com/drive/xyz#mcpProxyToken=tok-123&mcpProxyPort=8765"
        )
        assert info.manual_token == "tok-123&8765"
        assert info.port == 8765
