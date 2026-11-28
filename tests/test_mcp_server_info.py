"""The version obsearch reports in the MCP `initialize` handshake.

``create_mcp_server`` passes ``version=__version__`` to ``MCPServer``. Without
it mcp 2.x reports an empty version, and mcp 1.x (which took no ``version=``)
reported the *MCP library's* version as obsearch's — a confidently wrong number.

These tests fail loudly if an ``mcp`` upgrade changes either fallback again.
"""

from importlib.metadata import version
from pathlib import Path

from obsearch import __version__
from obsearch.core.vault import VaultService

from conftest import build_server


def _options(tmp_path: Path):
    mcp = build_server(VaultService(tmp_path), tmp_path.parent / "index" / "manifest.json")
    return mcp._lowlevel_server.create_initialization_options()


def test_initialize_reports_obsearch_version(tmp_path: Path):
    options = _options(tmp_path)

    assert options.server_name == "obsearch"
    assert options.server_version == __version__


def test_version_is_ours_and_not_the_mcp_library_version(tmp_path: Path):
    # The exact failure mode being guarded: these two are different strings, and
    # the fallback silently substitutes the wrong one.
    server_version = _options(tmp_path).server_version
    assert server_version != version("mcp")
    assert server_version != ""
