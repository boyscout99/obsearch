"""`serve` transport wiring.

The sandboxed deployment (server on the host, agent in a container with no
vault mount) hinges on two things being right: the CLI must map its transport
names onto the MCPServer ones, and the network transports must accept the
container's `Host: host.docker.internal:PORT` header — the SDK's
DNS-rebinding guard allows loopback only, so a missing allow-list entry
turns every tool call into a 421. mcp 2.x takes the bind address and the
guard at ``run()`` time, so that is where these tests look for them.
"""

import pytest

from obsearch.cli import main as cli

from conftest import http_status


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

    # Whatever the developer has exported must not decide what these assert.
    monkeypatch.delenv("OBSEARCH_TOKEN", raising=False)
    monkeypatch.setattr(cli, "_build_services", fake_build_services)
    monkeypatch.setattr("obsearch.server.mcp.create_mcp_server", fake_create)
    return captured


def test_stdio_is_the_default_and_stays_transport_only(spy):
    cli.main(["serve"])

    assert spy["transport"] == "stdio"
    # No host/port/allow-list leaks into the local path.
    assert spy["kwargs"] == {}
    assert spy["run"] == {}


@pytest.mark.parametrize(
    ("flag", "sdk_transport"), [("http", "streamable-http"), ("sse", "sse")]
)
def test_network_transports_bind_where_asked(spy, flag, sdk_transport, monkeypatch):
    # A 0.0.0.0 bind now requires a token (see test_auth.py); this test is
    # about where the transport lands, so it supplies one.
    monkeypatch.setenv("OBSEARCH_TOKEN", "token-long-enough-to-pass")
    cli.main(["serve", "--transport", flag, "--host", "0.0.0.0", "--port", "9100"])

    assert spy["transport"] == sdk_transport
    assert spy["run"]["host"] == "0.0.0.0"
    assert spy["run"]["port"] == 9100


def test_container_host_header_is_allowed_by_default(spy):
    cli.main(["serve", "--transport", "http", "--port", "9100"])

    allowed = spy["run"]["transport_security"].allowed_hosts
    assert "host.docker.internal:9100" in allowed
    assert "127.0.0.1:9100" in allowed
    assert "localhost:9100" in allowed


def test_extra_allowed_hosts_are_appended(spy):
    cli.main(
        [
            "serve",
            "--transport",
            "http",
            "--allowed-host",
            "vault.local:9000",
            "--allowed-host",
            "10.0.0.5:9000",
        ]
    )

    allowed = spy["run"]["transport_security"].allowed_hosts
    assert allowed[-2:] == ["vault.local:9000", "10.0.0.5:9000"]
    assert "host.docker.internal:9000" in allowed


class TestDnsRebindingGuard:
    """The allow-lists must be enforced on a real request, not just passed.

    mcp 2.x only turns the guard on by itself for a loopback bind, so a
    ``0.0.0.0`` bind is protected only because ``network_run_kwargs`` always
    builds the settings. The app below is bound to ``0.0.0.0`` for that reason.
    """

    @staticmethod
    def _status(**kwargs) -> int:
        from obsearch.server.mcp import create_mcp_server, network_run_kwargs

        security = network_run_kwargs(
            "0.0.0.0", 9000, allowed_hosts=["host.docker.internal:9000"], allowed_origins=[]
        )["transport_security"]
        mcp = create_mcp_server(vault=None, index=None, search=None)
        return http_status(mcp, transport_security=security, **kwargs)

    def test_allowed_authority_is_served(self):
        assert self._status(authority="host.docker.internal:9000") == 200

    def test_unlisted_authority_is_rejected(self):
        assert self._status(authority="evil.example:9000") == 421

    def test_allowing_an_authority_grants_no_browser_origin(self):
        # A page served from host.docker.internal cannot drive the vault...
        status = self._status(
            authority="host.docker.internal:9000", origin="http://host.docker.internal:9000"
        )
        assert status == 403

    def test_a_client_sending_no_origin_is_unaffected(self):
        # ...while a non-browser client, which sends no Origin, is served.
        assert self._status(authority="host.docker.internal:9000", origin=None) == 200


class TestOriginsAreNotDerivedFromHosts:
    """An `Origin` allowance is its own decision, asked for with its own flag."""

    def test_allowed_host_does_not_whitelist_the_matching_origin(self, spy):
        cli.main(["serve", "--transport", "http", "--allowed-host", "evil.com:9000"])

        assert "evil.com:9000" in spy["run"]["transport_security"].allowed_hosts
        assert spy["run"]["transport_security"].allowed_origins == []

    def test_allowed_origin_populates_origins_only(self, spy):
        cli.main(
            ["serve", "--transport", "http", "--allowed-origin", "http://localhost:3000"]
        )

        assert spy["run"]["transport_security"].allowed_origins == ["http://localhost:3000"]
        assert "http://localhost:3000" not in spy["run"]["transport_security"].allowed_hosts


class TestAllowListValidation:
    """Values that can never match a real header are typos — reject them loudly."""

    @pytest.mark.parametrize(
        "value",
        ["http://evil.com", "evil.com/path", "*.evil.com", "", "host:notaport"],
    )
    def test_malformed_allowed_host_is_rejected(self, spy, value):
        with pytest.raises(SystemExit):
            cli.main(["serve", "--transport", "http", "--allowed-host", value])

    @pytest.mark.parametrize(
        "value", ["evil.com", "http://evil.com/path", "*", "ftp://host"]
    )
    def test_malformed_allowed_origin_is_rejected(self, spy, value):
        with pytest.raises(SystemExit):
            cli.main(["serve", "--transport", "http", "--allowed-origin", value])

    @pytest.mark.parametrize(
        "value", ["vault.local:9000", "10.0.0.5:9000", "[::1]:9000", "vault.local"]
    )
    def test_well_formed_authorities_are_accepted(self, spy, value):
        cli.main(["serve", "--transport", "http", "--allowed-host", value])

        assert value in spy["run"]["transport_security"].allowed_hosts
