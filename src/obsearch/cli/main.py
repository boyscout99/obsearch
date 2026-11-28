"""CLI entry point: `obsearch serve | index`."""

import argparse
import logging
import re
import sys
from ipaddress import ip_address
from pathlib import Path
from typing import cast

from obsearch import __version__

# CLI transport name → the MCPServer transport string it maps to. `http` is
# the current standard (endpoint /mcp); `sse` is the legacy one (/sse), kept
# for clients that only speak it.
TRANSPORTS = {"stdio": "stdio", "http": "streamable-http", "sse": "sse"}

# Host authorities the DNS-rebinding guard accepts by default when serving
# over the network: loopback (host-local clients) plus the name a Docker
# Desktop container uses to reach the host, which is the whole point of the
# sandboxed deployment.
_DEFAULT_ALLOWED_HOSTS = ("127.0.0.1", "localhost", "[::1]", "host.docker.internal")

# `host[:port]` — a bracketed IPv6 literal or a DNS/IPv4 name, optional port.
_AUTHORITY = r"(?:\[[0-9A-Fa-f:]+\]|[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)(?::\d{1,5})?"
_HOST_PATTERN = re.compile(rf"^{_AUTHORITY}$")
_ORIGIN_PATTERN = re.compile(rf"^https?://{_AUTHORITY}$")


def _allowed_host(value: str) -> str:
    """Validate an ``--allowed-host`` value as a bare ``host[:port]`` authority.

    These go straight into the DNS-rebinding allow-list, where they are
    compared against the raw ``Host`` header. A value carrying a scheme, a
    path or a wildcard can never match one, so it is a typo that silently
    yields no allowance — worth rejecting loudly at the CLI rather than
    debugging as a 421 later.
    """

    value = value.strip()
    if not _HOST_PATTERN.match(value):
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a bare host authority — expected `host` or "
            "`host:port` (no scheme, path or wildcard), e.g. "
            "`vault.local:9000`"
        )
    return value


def _allowed_origin(value: str) -> str:
    """Validate an ``--allowed-origin`` value as ``scheme://host[:port]``.

    An ``Origin`` header is always a full origin; anything else cannot match.
    """

    value = value.strip().rstrip("/")
    if not _ORIGIN_PATTERN.match(value):
        raise argparse.ArgumentTypeError(
            f"{value!r} is not an origin — expected `http://host[:port]` or "
            "`https://host[:port]` with no path, e.g. `http://localhost:3000`"
        )
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="obsearch",
        description="MCP server for Obsidian vaults.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--vault",
        type=Path,
        default=None,
        help="Vault directory (overrides the config file).",
    )
    common.add_argument(
        "--profile",
        choices=["public", "full"],
        default="public",
        help=(
            "Privacy profile: 'public' (default) hides notes matching the "
            "configured privacy rules; 'full' serves everything (trusted "
            "local clients only)."
        ),
    )

    serve = subparsers.add_parser(
        "serve", parents=[common], help="Run the MCP server (stdio by default)."
    )
    serve.add_argument(
        "--transport",
        choices=sorted(TRANSPORTS),
        default="stdio",
        help=(
            "How clients reach the server: 'stdio' (default) for a client "
            "that spawns the process, 'http' for a network endpoint at "
            "/mcp, 'sse' for the legacy endpoint at /sse. The network "
            "transports serve a sandboxed agent running in a container, "
            "which reaches the vault only through these tools."
        ),
    )
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help=(
            "Bind address for --transport http|sse (default: 127.0.0.1). "
            "On Linux use 0.0.0.0 to be reachable from a container — that "
            "also exposes the port to the LAN, so firewall it."
        ),
    )
    serve.add_argument(
        "--port",
        type=int,
        default=9000,
        help="Bind port for --transport http|sse (default: 9000).",
    )
    serve.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        default=[],
        type=_allowed_host,
        metavar="HOST:PORT",
        help=(
            "Extra Host header value to accept (repeatable). Loopback and "
            "host.docker.internal on the serve port are always allowed. This "
            "grants no browser origin — see --allowed-origin."
        ),
    )
    serve.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help=(
            "Serve on a non-loopback address without OBSEARCH_TOKEN. Every "
            "host that can reach the port then has full read access to the "
            "served profile of your vault, plus reindex_vault. Only sensible "
            "when something else (a firewall, a private network) is doing the "
            "authenticating."
        ),
    )
    serve.add_argument(
        "--allowed-origin",
        action="append",
        dest="allowed_origins",
        default=[],
        type=_allowed_origin,
        metavar="SCHEME://HOST:PORT",
        help=(
            "Browser Origin header value to accept (repeatable). Empty by "
            "default: only browsers send Origin, and requests without one are "
            "allowed, so ordinary MCP clients never need this. Set it only to "
            "let a specific web page call the server."
        ),
    )

    subparsers.add_parser(
        "index", parents=[common], help="Build (or rebuild) the search index."
    )

    args = parser.parse_args(argv)
    if args.command == "serve":
        _serve(
            args.vault,
            args.profile,
            transport=args.transport,
            host=args.host,
            port=args.port,
            allowed_hosts=args.allowed_hosts,
            allowed_origins=args.allowed_origins,
            allow_unauthenticated=args.allow_unauthenticated,
        )
    elif args.command == "index":
        _index(args.vault, args.profile)


def _build_services(vault_override: Path | None, profile: str, allow_download: bool = False):
    """Wire the service graph shared by every CLI command.

    Args:
        vault_override: ``--vault`` flag value, overriding the config file.
        profile: Privacy profile (``public`` | ``full``).
        allow_download: Permit a first-run embedding-model download. Only
            the ``index`` command sets this (plan §7.10) — the MCP server
            must start instantly and never download inside a request.
    """

    from obsearch.config import cache_dir, index_dir, load_config
    from obsearch.core.vault import VaultService
    from obsearch.index.embeddings import (
        CachedEmbedder,
        FastEmbedBackend,
        OllamaBackend,
    )
    from obsearch.index.manifest import ManifestStore
    from obsearch.index.service import IndexService
    from obsearch.index.vectors import VectorIndex
    from obsearch.privacy import PrivacyEngine, Profile
    from obsearch.retrieval.rerank import FlashRankReranker
    from obsearch.retrieval.search import SearchService, resolve_dense_floor

    try:
        config = load_config(vault_override)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc

    policy = PrivacyEngine(config.privacy_rules, profile=cast("Profile", profile))
    vault = VaultService(
        config.vault_path,
        vault_name=config.vault_name,
        ignore_patterns=config.ignore_patterns,
        policy=policy,
    )
    idx_dir = index_dir(config.vault_path, profile)
    manifest_store = ManifestStore(idx_dir / "manifest.json")

    emb = config.embeddings
    backend = None
    if emb.backend == "fastembed":
        backend = FastEmbedBackend(
            emb.resolved_model, cache_dir() / "models", allow_download=allow_download
        )
    elif emb.backend == "ollama":
        backend = OllamaBackend(
            emb.ollama_base_url, emb.resolved_model, num_ctx=emb.ollama_num_ctx
        )
    elif emb.backend != "none":
        logging.warning(
            "Unknown embeddings backend %r — semantic search disabled", emb.backend
        )

    vectors = None
    embedder = None
    if backend is not None:
        # Per-profile disk cache: a public-profile process never opens a
        # cache file holding vectors of private chunks (plan §5).
        embedder = CachedEmbedder(backend, db_path=idx_dir / "embed_cache.sqlite3")
        vectors = VectorIndex(idx_dir / "chroma", collection_name=f"vault_{profile}")

    index = IndexService(vault, manifest_store, vectors=vectors, embedder=embedder)
    # Cross-encoder model lives in the shared XDG cache; only the `index`
    # command may download it (plan §7.10) — in `serve` the reranker stays
    # a no-op until the model exists on disk.
    reranker = FlashRankReranker(
        cache_dir() / "flashrank", allow_download=allow_download
    )
    # The floor is an absolute cosine, so it is only meaningful against the
    # model that produced the vectors — resolved here, where the backend is
    # known, rather than baked into the search service.
    search = SearchService(
        index,
        vault,
        reranker=reranker,
        dense_relevance_floor=(
            resolve_dense_floor(backend.model_id, config.retrieval.dense_relevance_floor)
            if backend is not None
            else None
        ),
    )
    return config, vault, index, search, reranker


def _configure_logging() -> None:
    """Send logs to stderr and mute per-request HTTP chatter.

    stdout belongs to the MCP stdio transport under `serve` and to the
    result summary under `index`, so everything logged goes to stderr.
    httpx logs one INFO line per request, which for an Ollama backend means
    a line per embedded note — pure noise that also fights the progress bar
    for the same terminal line.
    """

    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _serve(
    vault_override: Path | None,
    profile: str,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 9000,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
    allow_unauthenticated: bool = False,
) -> None:
    _configure_logging()

    from obsearch.server.mcp import create_mcp_server, network_run_kwargs

    token = _resolve_token(transport, host, allow_unauthenticated)
    config, vault, index, search, _reranker = _build_services(vault_override, profile)

    logging.info("Serving vault %s with privacy profile %r", config.vault_path, profile)
    # The index is built lazily on the first search so the server process
    # starts instantly and MCP clients never time out on the handshake.
    if transport == "stdio":
        # No network, no headers, nothing to authenticate: the client already
        # owns this process and its stdin.
        server = create_mcp_server(vault, index, search)
        server.run(transport="stdio")
        return

    allowed = [f"{h}:{port}" for h in _DEFAULT_ALLOWED_HOSTS]
    allowed += allowed_hosts or []
    server = create_mcp_server(vault, index, search, host=host, port=port, auth_token=token)
    path = "/mcp" if transport == "http" else "/sse"
    logging.info("MCP endpoint: http://%s:%d%s", host, port, path)
    logging.info(
        "Authentication: %s",
        "bearer token required"
        if token
        else "none — anything that can reach this port can read the vault",
    )
    server.run(
        transport=TRANSPORTS[transport],
        **network_run_kwargs(
            host,
            port,
            allowed_hosts=allowed,
            # Deliberately not derived from `allowed`: allowing an authority
            # is not a decision to let web pages on that name drive the vault.
            allowed_origins=allowed_origins or [],
        ),
    )


def _is_loopback(host: str) -> bool:
    """Return whether *host* can only be reached from this machine."""

    if host in ("localhost", ""):
        return True
    try:
        return ip_address(host.strip("[]")).is_loopback
    except ValueError:
        # A hostname we cannot resolve offline. Treated as non-loopback: the
        # safe assumption when the answer decides whether auth is required.
        return False


def _resolve_token(transport: str, host: str, allow_unauthenticated: bool) -> str | None:
    """Return the shared secret to serve with, refusing unsafe combinations.

    Binding to a non-loopback address publishes the vault to every host that
    can route to the port — the LAN, and on a misconfigured network more than
    that. That is the one case where a missing token is not a preference but a
    mistake, so it is refused rather than warned about. Loopback stays
    token-optional: the local stdio-equivalent workflow is unchanged.

    Args:
        transport: CLI transport name; ``stdio`` needs no token.
        host: Bind address requested for the network transports.
        allow_unauthenticated: Explicit opt-out of the refusal above.
    """

    from obsearch.server.auth import TOKEN_ENV_VAR, read_token

    try:
        token = read_token()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2) from exc

    if transport == "stdio":
        if token is not None:
            logging.info(
                "%s is set but stdio has no network to authenticate — ignoring it",
                TOKEN_ENV_VAR,
            )
        return None

    if token is None and not _is_loopback(host) and not allow_unauthenticated:
        print(
            f"Refusing to serve on {host!r} without authentication.\n"
            "Binding off loopback exposes the vault to every host that can "
            f"reach this port. Set a shared secret:\n"
            f"  export {TOKEN_ENV_VAR}=$(python -c 'import secrets; "
            "print(secrets.token_urlsafe(32))')\n"
            f"Clients then send `Authorization: Bearer ${TOKEN_ENV_VAR}`.\n"
            "Pass --allow-unauthenticated to serve anyway (not recommended).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if token is None and not _is_loopback(host):
        logging.warning(
            "Serving on %s with --allow-unauthenticated: every host that can "
            "reach this port has full read access to the served vault profile.",
            host,
        )
    return token


def _index(vault_override: Path | None, profile: str) -> None:
    _configure_logging()

    from obsearch.cli.progress import progress_bar

    config, _vault, index, _search, reranker = _build_services(
        vault_override, profile, allow_download=True
    )
    if config.embeddings.backend == "fastembed":
        print(
            "Note: the first run downloads the embedding model "
            f"({config.embeddings.resolved_model}) into ~/.cache — one-time, "
            "a few minutes."
        )
    print(f"Indexing {config.vault_path} (profile: {profile})…")
    if not reranker.ensure_model():
        print("Note: reranker model unavailable — search works without reranking.")
    report = index.reindex(progress=progress_bar("Embedding"))
    semantic = (
        f"{report['embedded_files']} note(s) embedded"
        if report["semantic"]
        else "semantic search unavailable (keyword index only)"
    )
    print(
        f"Indexed {report['files']} files ({report['chunks']} chunks): "
        f"+{report['added']} added, ~{report['changed']} changed, "
        f"-{report['removed']} removed. {semantic}."
    )


if __name__ == "__main__":
    main()
