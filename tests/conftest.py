"""Shared test helpers."""

import asyncio
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from obsearch.core.vault import VaultService
from obsearch.index.manifest import ManifestStore
from obsearch.index.service import IndexService
from obsearch.retrieval.search import SearchService
from obsearch.server.mcp import create_mcp_server


def build_server(vault: VaultService, manifest_path: Path) -> MCPServer:
    """Wire a full MCP server around a vault, mirroring the CLI wiring."""

    index = IndexService(vault, ManifestStore(manifest_path))
    return create_mcp_server(vault, index, SearchService(index, vault))


def call_tool(mcp: MCPServer, name: str, arguments: dict) -> str:
    """Call a tool synchronously and return its text payload.

    A tool failure raises ``ToolError`` out of ``MCPServer.call_tool`` (a crash
    raises its ``UnexpectedToolError`` subclass), so tests assert on it with
    ``pytest.raises`` rather than inspecting ``is_error``."""

    result = asyncio.run(mcp.call_tool(name, arguments))
    return result.content[0].text


_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}


def http_status(
    mcp: MCPServer,
    *,
    authority: str = "127.0.0.1:9000",
    origin: str | None = None,
    token: str | None = None,
    transport_security=None,
    method: str = "POST",
    path: str = "/mcp",
) -> int:
    """Send one request through the real streamable-HTTP app; return the status.

    Exercises the SDK middleware obsearch configures (DNS-rebinding guard,
    bearer auth) as a client would meet it, rather than peeking at private
    attributes that a library upgrade is free to rename.
    """

    from starlette.testclient import TestClient

    app = mcp.streamable_http_app(host="0.0.0.0", transport_security=transport_security)
    headers = {"Accept": "application/json, text/event-stream"}
    if origin is not None:
        headers["Origin"] = origin
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    with TestClient(app, base_url=f"http://{authority}") as client:
        if method == "POST":
            response = client.post(path, json=_INITIALIZE, headers=headers)
        else:
            response = client.request(method, path, headers=headers)
    return response.status_code
