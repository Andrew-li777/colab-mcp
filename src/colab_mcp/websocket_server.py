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
import contextlib
import logging
import secrets

import anyio
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
import mcp.types as types
from mcp.shared.message import SessionMessage
from pydantic_core import ValidationError
import websockets
from websockets.asyncio.server import ServerConnection
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response
from websockets.typing import Subprotocol


COLAB = "https://colab.research.google.com"
COLAB_ALT_DOMAIN = "https://colab.google.com"
SCRATCH_PATH = "/notebooks/empty.ipynb"


class _PnaServerConnection(ServerConnection):
    """ServerConnection subclass that answers HTTP OPTIONS PNA preflights."""

    def __init__(self, *args, colab_ws_server: "ColabWebSocketServer", **kwargs):
        super().__init__(*args, **kwargs)
        self._colab_ws_server = colab_ws_server
        self._preflight_checked = False
        self._preflight_buf = bytearray()
        self._handled_options = False

    def data_received(self, data: bytes) -> None:
        if self._handled_options:
            return
        if not self._preflight_checked:
            self._preflight_buf.extend(data)
            prefix = bytes(self._preflight_buf)
            if not b"OPTIONS ".startswith(prefix[:8]) and not prefix.startswith(
                b"OPTIONS "
            ):
                self._preflight_checked = True
                self._preflight_buf.clear()
                super().data_received(prefix)
                return
            if b"\r\n\r\n" not in prefix:
                if len(self._preflight_buf) > 8192:
                    self._preflight_checked = True
                    self._preflight_buf.clear()
                    super().data_received(prefix)
                return
            self._preflight_checked = True
            self._handle_options_preflight(prefix)
            self._preflight_buf.clear()
            return
        super().data_received(data)

    def _handle_options_preflight(self, raw_request: bytes) -> None:
        self._handled_options = True
        head = raw_request.split(b"\r\n\r\n", 1)[0].decode("latin-1", "replace")
        origin = None
        for line in head.split("\r\n")[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip().lower() == "origin":
                    origin = v.strip()
                    break

        if origin and origin not in self._colab_ws_server.allowed_origins:
            raw_resp = (
                "HTTP/1.1 403 Forbidden\r\n"
                "Content-Length: 0\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1")
        else:
            hdrs = self._colab_ws_server._cors_preflight_headers(origin)
            hdr_lines = "".join(f"{k}: {v}\r\n" for k, v in hdrs)
            raw_resp = (
                "HTTP/1.1 204 No Content\r\n"
                f"{hdr_lines}"
                "Content-Length: 0\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1")

        self.transport.write(raw_resp)
        self.transport.close()

    def connection_lost(self, exc: BaseException | None) -> None:
        super().connection_lost(exc)
        if self._handled_options:
            self.protocol.handshake_exc = None


class ColabWebSocketServer:
    """
    A WebSocket server designed to accept a single connection specifically
    from a Google Colab session (colab.google.com).
    """

    def __init__(self, host="127.0.0.1"):
        # Bind IPv4-only by default so dual-stack localhost on Windows cannot
        # split IPv4 and IPv6 onto different ephemeral ports.
        self.host = host
        self.port = 0
        self.connection_lock = asyncio.Lock()
        self.connection_live = asyncio.Event()
        self.allowed_origins = [COLAB, COLAB_ALT_DOMAIN]
        self._server: websockets.Server | None = None

        self.read_stream: MemoryObjectReceiveStream[SessionMessage | Exception]
        self._read_stream_writer: MemoryObjectSendStream[SessionMessage | Exception]
        self.write_stream: MemoryObjectSendStream[SessionMessage]
        self._write_stream_reader: MemoryObjectReceiveStream[SessionMessage]

        self._allocate_streams()
        self.token = secrets.token_urlsafe(16)

    def _allocate_streams(self) -> None:
        self._read_stream_writer, self.read_stream = anyio.create_memory_object_stream(
            0
        )
        self.write_stream, self._write_stream_reader = (
            anyio.create_memory_object_stream(0)
        )

    def reset_streams(self) -> None:
        """Close current memory streams and allocate fresh streams for reconnect."""
        for stream in (
            self._read_stream_writer,
            self.read_stream,
            self.write_stream,
            self._write_stream_reader,
        ):
            with contextlib.suppress(Exception):
                stream.close()
        self._allocate_streams()

    def _cors_preflight_headers(self, origin: str | None) -> list[tuple[str, str]]:
        """Headers required for Chrome Private Network Access (PNA) preflight."""
        allowed_origin = origin if origin in self.allowed_origins else COLAB
        return [
            ("Access-Control-Allow-Origin", allowed_origin),
            ("Access-Control-Allow-Methods", "GET, OPTIONS"),
            (
                "Access-Control-Allow-Headers",
                "authorization,content-type,sec-websocket-protocol,"
                "sec-websocket-key,sec-websocket-version,sec-websocket-extensions",
            ),
            ("Access-Control-Allow-Private-Network", "true"),
            ("Access-Control-Allow-Credentials", "true"),
            ("Access-Control-Max-Age", "86400"),
        ]

    def _augment_handshake_response(
        self,
        connection: ServerConnection,
        request: Request,
        response: Response,
    ) -> Response:
        del connection, request
        response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    async def _read_from_socket(self, websocket):
        """Listens to the socket and puts messages into the read stream."""
        try:
            async for msg in websocket:
                try:
                    client_message = types.JSONRPCMessage.model_validate_json(msg)
                except ValidationError as exc:
                    with contextlib.suppress(
                        anyio.ClosedResourceError, anyio.BrokenResourceError
                    ):
                        await self._read_stream_writer.send(exc)
                    continue
                with contextlib.suppress(
                    anyio.ClosedResourceError, anyio.BrokenResourceError
                ):
                    await self._read_stream_writer.send(SessionMessage(client_message))
        except (anyio.ClosedResourceError, anyio.BrokenResourceError):
            pass

    async def _write_to_socket(self, websocket):
        """Reads from the write stream and sends over the socket."""
        try:
            while True:
                msg = await self._write_stream_reader.receive()

                try:
                    json_obj = msg.message.model_dump_json(
                        by_alias=True, exclude_none=True
                    )
                    await websocket.send(json_obj)
                except ConnectionClosed:
                    break
        except (anyio.ClosedResourceError, anyio.EndOfStream):
            pass

    def _validate_authorization(self, websocket: ServerConnection, request: Request):
        del websocket
        upgrade = request.headers.get("Upgrade", "").lower()
        if upgrade != "websocket":
            origin = request.headers.get("Origin")
            if origin and origin not in self.allowed_origins:
                return Response(403, "Forbidden origin", Headers([]))
            return Response(
                204, "No Content", Headers(self._cors_preflight_headers(origin))
            )

        if request.path.find(f"access_token={self.token}") != -1:
            return None
        try:
            headers: Headers = request.headers
            auth_header = headers.get("Authorization")
            if not auth_header:
                return Response(401, "Missing authorization", Headers([]))
            scheme, token = auth_header.split(None, 1)
            if scheme.lower() != "bearer":
                return Response(400, "Invalid authorization header", Headers([]))
        except ValueError:
            return Response(400, "Invalid header format", Headers([]))
        if token == self.token:
            return None
        return Response(403, "Bad authorization token", Headers([]))

    async def _connection_handler(self, websocket: ServerConnection):
        """
        Handles incoming websocket connections.
        Validates Origin and ensures single-client exclusivity.
        """
        if self.connection_lock.locked():
            logging.warning(
                f"Connection rejected: {websocket.remote_address}. A client is already connected"
            )
            await websocket.close(code=1013, reason="Server is busy")
            return

        async with self.connection_lock:
            try:
                self.connection_live.set()

                reading_task = asyncio.create_task(self._read_from_socket(websocket))
                writing_task = asyncio.create_task(self._write_to_socket(websocket))
                _, pending = await asyncio.wait(
                    [reading_task, writing_task], return_when=asyncio.FIRST_COMPLETED
                )

                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

            except websockets.exceptions.ConnectionClosed as e:
                logging.info(f"Connection closed: {e.code} - {e.reason}")
                with contextlib.suppress(
                    anyio.ClosedResourceError, anyio.BrokenResourceError
                ):
                    await self._read_stream_writer.send(
                        Exception("Colab Frontend disconnected")
                    )
            except Exception as e:
                logging.error(f"Unexpected error: {e}")
            finally:
                self.connection_live.clear()
                with contextlib.suppress(Exception):
                    self._read_stream_writer.close()

    async def __aenter__(self):
        self._server = await websockets.serve(
            self._connection_handler,
            host=self.host,
            port=0,
            subprotocols=[Subprotocol("mcp")],
            origins=self.allowed_origins,
            process_request=self._validate_authorization,
            process_response=self._augment_handshake_response,
            create_connection=lambda *a, **kw: _PnaServerConnection(
                *a, colab_ws_server=self, **kw
            ),
        )
        ports = {sock.getsockname()[1] for sock in self._server.sockets}
        if len(ports) != 1:
            addrs = [sock.getsockname() for sock in self._server.sockets]
            raise RuntimeError(
                f"WebSocket server bound to multiple ports ({sorted(ports)}): {addrs}"
            )
        self.port = ports.pop()
        logging.info(f"Starting WebSocket server on ws://{self.host}:{self.port}")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        logging.info("Closing WebSocket server")
        if self._server:
            self._server.close()
            self.write_stream.close()
            self.read_stream.close()
            await self._server.wait_closed()
