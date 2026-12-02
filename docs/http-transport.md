# Serving obsearch over HTTP

By default `obsearch serve` speaks stdio: your MCP client spawns it per session, and there is no daemon and no open port. The network transports exist for one main use, the [Tier 1 sandbox](../README.md#the-second-door-agents-with-file-tools), where the agent runs in a container with no vault mount and reaches your notes only through an MCP endpoint on the host. A complete, working setup for that is in [`examples/tier1-sandbox/`](../examples/tier1-sandbox/).

This page covers what you need to know before exposing that endpoint.

## Starting the server

```bash
uvx obsearch index            # one-time, trusted
uvx obsearch serve --transport http --profile public
```

Unlike stdio, this is a long-running background process you start yourself. It listens on `127.0.0.1:9000` and serves the MCP endpoint at `/mcp`. Use `--transport sse` instead for the legacy `/sse` endpoint, for clients that only speak SSE.

A client in a container points at it like this (`.mcp.json`). Note there is **no vault volume** in the container's `docker-compose.yml`:

```json
{
  "mcpServers": {
    "obsearch": {
      "type": "http",
      "url": "http://host.docker.internal:9000/mcp",
      "headers": { "Authorization": "Bearer ${OBSEARCH_TOKEN}" }
    }
  }
}
```

## Allowed hosts

The server accepts the `Host: host.docker.internal:9000` header out of the box; the SDK's DNS-rebinding guard rejects everything else, and `--allowed-host HOST:PORT` extends the list if your setup needs it.

## Authentication

Set `OBSEARCH_TOKEN` to a shared secret and the HTTP/SSE transports require it on every request as `Authorization: Bearer <token>`:

```bash
export OBSEARCH_TOKEN=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
obsearch serve --transport http --host 0.0.0.0
```

It is an environment variable rather than a flag so the secret stays out of `ps` output and shell history. Binding to a **non-loopback** address without it is refused outright — pass `--allow-unauthenticated` if you really mean it. Loopback binds stay token-optional, and `stdio` ignores the variable entirely.

## Browser origins

`--allowed-host` governs the `Host` header only; it grants no browser access. To let a specific web page call the server, list its origin explicitly with `--allowed-origin http://localhost:3000`. The default is an empty origin list, which costs ordinary MCP clients nothing: only browsers send `Origin`, and requests without one are allowed.

## Networking caveat

Read this before deploying:

- **macOS / Windows (Docker Desktop):** the default `--host 127.0.0.1` is reachable from the container via `host.docker.internal` and **not** exposed to your LAN. A token is optional here. If your container runs a default-deny egress firewall, allow the resolved `host.docker.internal` address — it is the vpnkit gateway (`192.168.65.254`), not the bridge gateway, so a "trust the local /24" rule does not cover it.
- **Linux:** `127.0.0.1` is not reachable from a container. Bind `--host 0.0.0.0` and run the container with `--add-host=host.docker.internal:host-gateway`. **This exposes the port to your LAN**, so `OBSEARCH_TOKEN` is required — the server will not start off loopback without one. Firewalling the port to the Docker bridge on top of that is still worth doing.

All `serve` flags are listed in the [CLI reference](../README.md#cli).
