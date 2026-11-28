"""Bearer-token auth on the network transports.

The rule these tests pin: loopback stays token-optional (the local workflow is
unchanged), and binding anywhere else without a token is *refused* rather than
warned about — a LAN-reachable endpoint with no auth hands every host on the
network full read access to the served vault profile plus `reindex_vault`.

Most assertions stay at the wiring level, as in test_cli_serve.py: what the
CLI resolves and what reaches the server. `TestTokenReachesTheSdk` sends real
requests through the SDK's app, because what obsearch owns there is the
*configuration* — a verifier that is passed but never enforced, or an OAuth
metadata route mounted by accident, only shows up on the wire.
"""

import asyncio

import pytest

from obsearch.cli import main as cli
from obsearch.server.auth import TOKEN_ENV_VAR, StaticTokenVerifier, read_token

from conftest import http_status

TOKEN = "s3cret-token-long-enough"


@pytest.fixture
def spy(monkeypatch):
    """Run `main()` up to the transport call, capturing how it got there."""

    captured: dict = {}

    class FakeServer:
        def run(self, transport, **kwargs):
            captured["transport"] = transport
            captured["run"] = kwargs

    def fake_build_services(vault_override, profile, allow_download=False):
        class Config:
            vault_path = "/vault"

        return Config(), "vault", "index", "search", "reranker"

    def fake_create(vault, index, search, **kwargs):
        captured["kwargs"] = kwargs
        return FakeServer()

    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    monkeypatch.setattr(cli, "_build_services", fake_build_services)
    monkeypatch.setattr("obsearch.server.mcp.create_mcp_server", fake_create)
    return captured


class TestTokenVerifier:
    def test_the_configured_token_is_accepted(self):
        verifier = StaticTokenVerifier(TOKEN)

        access = asyncio.run(verifier.verify_token(TOKEN))

        assert access is not None
        assert access.client_id == "obsearch"

    @pytest.mark.parametrize(
        "presented", ["", "wrong", TOKEN + "x", TOKEN[:-1], TOKEN.upper()]
    )
    def test_anything_else_is_rejected(self, presented):
        assert asyncio.run(StaticTokenVerifier(TOKEN).verify_token(presented)) is None


class TestTokenFromEnvironment:
    def test_unset_and_blank_read_as_no_token(self):
        assert read_token({}) is None
        assert read_token({TOKEN_ENV_VAR: "   "}) is None

    def test_surrounding_whitespace_is_stripped(self):
        # A token pasted into a shell profile often carries a trailing newline;
        # silently authenticating against the untrimmed form would reject every
        # correctly-typed request.
        assert read_token({TOKEN_ENV_VAR: f"  {TOKEN}\n"}) == TOKEN

    def test_a_token_too_short_to_matter_is_an_error_not_a_default(self):
        # Failing loudly beats starting a server that reports auth as enabled
        # while protecting nothing.
        with pytest.raises(ValueError, match="at least"):
            read_token({TOKEN_ENV_VAR: "short"})


class TestServeRefusesUnsafeCombinations:
    def test_non_loopback_without_a_token_exits(self, spy, capsys):
        with pytest.raises(SystemExit) as exit_info:
            cli.main(["serve", "--transport", "http", "--host", "0.0.0.0"])

        assert exit_info.value.code != 0
        message = capsys.readouterr().err
        assert TOKEN_ENV_VAR in message
        assert "--allow-unauthenticated" in message
        # Refused *before* any vault was opened or any port bound.
        assert "kwargs" not in spy

    def test_non_loopback_with_a_token_serves_authenticated(self, spy, monkeypatch):
        monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)

        cli.main(["serve", "--transport", "http", "--host", "0.0.0.0"])

        assert spy["kwargs"]["auth_token"] == TOKEN

    def test_allow_unauthenticated_is_the_explicit_opt_out(self, spy):
        cli.main(
            [
                "serve",
                "--transport",
                "http",
                "--host",
                "0.0.0.0",
                "--allow-unauthenticated",
            ]
        )

        assert spy["kwargs"]["auth_token"] is None

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.0.0.2"])
    def test_loopback_without_a_token_still_starts(self, spy, host):
        cli.main(["serve", "--transport", "http", "--host", host])

        assert spy["kwargs"]["auth_token"] is None

    def test_an_unresolvable_hostname_counts_as_non_loopback(self, spy):
        # Fail closed when we cannot tell: the answer decides whether auth is
        # required at all.
        with pytest.raises(SystemExit):
            cli.main(["serve", "--transport", "http", "--host", "vault.local"])

    def test_stdio_ignores_the_token_entirely(self, spy, monkeypatch):
        monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)

        cli.main(["serve"])

        # stdio takes no host/port/auth kwargs at all — there is no network
        # there to authenticate.
        assert spy["kwargs"] == {}

    def test_a_malformed_token_stops_the_server(self, spy, monkeypatch, capsys):
        monkeypatch.setenv(TOKEN_ENV_VAR, "tooshort")

        with pytest.raises(SystemExit):
            cli.main(["serve", "--transport", "http"])

        assert "at least" in capsys.readouterr().err


class TestTokenReachesTheSdk:
    """The verifier must be enforced by the served app, not just be passed."""

    def test_auth_settings_accompany_the_verifier(self):
        from obsearch.server.mcp import create_mcp_server

        mcp = create_mcp_server(
            vault=None,
            index=None,
            search=None,
            host="0.0.0.0",
            port=9000,
            auth_token=TOKEN,
        )

        assert isinstance(mcp._token_verifier, StaticTokenVerifier)
        assert mcp.settings.auth is not None
        # A resource_server_url would mount /.well-known/oauth-protected-resource,
        # advertising an authorization server that does not exist here.
        assert mcp.settings.auth.resource_server_url is None

    def test_no_token_leaves_the_endpoint_open(self):
        from obsearch.server.mcp import create_mcp_server

        mcp = create_mcp_server(
            vault=None, index=None, search=None, host="127.0.0.1", port=9000
        )

        assert mcp._token_verifier is None
        assert mcp.settings.auth is None

    @staticmethod
    def _authed_server():
        from obsearch.server.mcp import create_mcp_server

        return create_mcp_server(
            vault=None, index=None, search=None, host="0.0.0.0", port=9000, auth_token=TOKEN
        )

    def test_a_request_without_the_token_is_refused(self):
        assert http_status(self._authed_server()) == 401

    def test_a_request_with_the_wrong_token_is_refused(self):
        assert http_status(self._authed_server(), token=TOKEN + "x") == 401

    def test_a_request_with_the_token_is_served(self):
        assert http_status(self._authed_server(), token=TOKEN) == 200

    def test_no_oauth_metadata_is_advertised(self):
        status = http_status(
            self._authed_server(),
            method="GET",
            path="/.well-known/oauth-protected-resource",
        )
        assert status == 404
