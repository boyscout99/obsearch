"""Bearer-token authentication for the network transports.

The token is a single shared secret read from the ``OBSEARCH_TOKEN``
environment variable — deliberately *not* a CLI flag, which would put the
secret in ``ps`` output, in shell history, and in any process listing the
sandboxed container can read.

This is intentionally not OAuth. The deployment is one server, one client,
both under the same person's control; a shared secret is the honest shape of
that trust relationship, and the MCP SDK's ``TokenVerifier`` seam accepts it
directly. stdio is unaffected: there is no network there to authenticate.
"""

import os
import secrets

from mcp.server.auth.provider import AccessToken

#: Environment variable holding the shared secret.
TOKEN_ENV_VAR = "OBSEARCH_TOKEN"

#: Rejected as too short to be worth having. Not a strength estimate — it
#: catches `OBSEARCH_TOKEN=x` and empty-after-trim values, which otherwise
#: look like auth is on while offering nothing.
MIN_TOKEN_LENGTH = 16


class StaticTokenVerifier:
    """Accept exactly one bearer token; reject everything else.

    Implements the SDK's ``TokenVerifier`` protocol. The comparison is
    constant-time: a naive ``==`` leaks the shared secret's prefix through
    response timing, and this endpoint is reachable by anything on the LAN
    whenever it is bound off loopback — which is the only case where auth is
    required at all.
    """

    def __init__(self, token: str) -> None:
        self._token = token

    async def verify_token(self, token: str) -> AccessToken | None:
        if not secrets.compare_digest(token, self._token):
            return None
        # Scopes stay empty: there is one principal and it may use every tool.
        # Per-tool authorisation would be a privacy control, and this project
        # puts those in the privacy profile, not in the token.
        return AccessToken(token=token, client_id="obsearch", scopes=[])


def read_token(env: dict[str, str] | None = None) -> str | None:
    """Return the configured shared secret, or ``None`` when unset.

    Args:
        env: Environment mapping to read; defaults to the process environment.

    Raises:
        ValueError: If the variable is set but too short to be meaningful.
            Failing here beats starting a server that looks authenticated.
    """

    raw = (env if env is not None else os.environ).get(TOKEN_ENV_VAR)
    if raw is None:
        return None
    token = raw.strip()
    if not token:
        return None
    if len(token) < MIN_TOKEN_LENGTH:
        raise ValueError(
            f"{TOKEN_ENV_VAR} must be at least {MIN_TOKEN_LENGTH} characters. "
            "Generate one with: python -c 'import secrets; "
            "print(secrets.token_urlsafe(32))'"
        )
    return token
