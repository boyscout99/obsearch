# Tier 1 sandbox — agent in a container, vault on the host

A working Docker Compose setup for the [Tier 1 privacy model](../../README.md#the-second-door-agents-with-file-tools): Claude Code runs in a container with **no vault mount**, and reaches your notes only through the obsearch MCP endpoint on the host.

```
HOST                                CONTAINER (this example)
┌─────────────────────────┐         ┌──────────────────────────┐
│ vault (files)           │         │ Claude Code              │
│ obsearch serve          │◀──HTTP──│  no vault mount          │
│   --transport http      │  :9000  │  Bash/Read see nothing   │
│   --profile public      │         │  MCP is the only channel │
└─────────────────────────┘         └──────────────────────────┘
       host.docker.internal:9000
```

The container's filesystem simply does not contain the vault, so the agent's own `Bash` and `Read` tools have nothing to find. Every path to your notes goes through the MCP server, which enforces the privacy profile.

## Run it

**1. Start the server on the host** (not in the container):

```bash
uvx obsearch index            # one-time, trusted
uvx obsearch serve --transport http --profile public
```

On Linux the server must bind `--host 0.0.0.0` to be reachable from the container, and `obsearch serve` then **requires** a token — it refuses to publish your vault to the network unauthenticated:

```bash
export OBSEARCH_TOKEN=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
uvx obsearch serve --transport http --host 0.0.0.0 --profile public
```

**2. Configure the workspace and, on Linux, the token:**

```bash
cp .env.example .env    # set WORKSPACE_DIR, and OBSEARCH_TOKEN if you set one
```

Without `WORKSPACE_DIR`, the agent gets the empty `workspace/` directory next to this file. It must **not** be your vault — pointing it there reopens exactly the door this setup closes. `OBSEARCH_TOKEN` must match what the server was started with; `.mcp.json` sends it as `Authorization: Bearer`.

**3. Get a shell:**

```bash
docker compose run --rm claude
```

Then `/login` inside the container (config lives in a named volume, so this is once per volume, not once per run) and check the connection with `/mcp` — you should see `obsearch` connected.

## What's in here

| File | Role |
| --- | --- |
| `docker-compose.yml` | The sandbox service. Note what is *absent*: no vault volume. |
| `Dockerfile` | Node 24 LTS + a pinned Claude Code, adapted from the official devcontainer image. No MCP runtime: the server lives on the host. |
| `init-firewall.sh` | Default-deny egress firewall, run from the entrypoint on every start. |
| `.mcp.json` | Points the container at the host MCP endpoint; mounted read-only. |

## Notes

**The firewall is the security model, not cap-dropping.** The service grants `NET_ADMIN` and `NET_RAW` and allows `sudo` precisely so the entrypoint can install iptables rules. Adding `cap_drop: ALL` or `no-new-privileges` would break the firewall rather than harden it. Egress is default-deny with an allowlist: GitHub, npm, the Anthropic API, and the host's MCP port.

**Egress is narrow on purpose.** DNS is restricted to the resolvers in the container's own `/etc/resolv.conf`, not open to every nameserver on the internet: DNS is a bidirectional channel, and an agent that has read your notes through the MCP tools could otherwise encode them into lookups against a nameserver someone else runs. There is no blanket outbound SSH rule either — `git` and `gh` use HTTPS, which the GitHub ranges already cover. If you need another destination, add it to the `allowed-domains` ipset rather than opening a port to everywhere.

**The host is reachable on one port, not as a whole.** `init-firewall.sh` allows TCP to the gateway on the MCP port only (`MCP_PORT`, default 9000), instead of the previous "trust the entire /24", which on a bridge network meant every other container on your machine. On Docker Desktop `host.docker.internal` resolves to the vpnkit gateway (`192.168.65.254`) rather than the bridge gateway, so both addresses get the same port-scoped rule. The script verifies both directions at the end: the MCP port reachable, other host ports refused.

**Build-time downloads are verified.** The base image is pinned by digest and Claude Code by exact version; `git-delta` and `zsh-in-docker` are checksummed before being installed or run. Bump the version and the checksum together — that coupling is deliberate. Dependabot moves the base-image digest within `node:24`; moving to the next Node LTS, or to a newer Claude Code, is a manual bump.

**Linux needs two changes.** The host server must bind `--host 0.0.0.0` (containers cannot reach the host's `127.0.0.1`), and the service needs the `extra_hosts` entry that is commented out in `docker-compose.yml`. Binding `0.0.0.0` exposes the port to your LAN, so `obsearch serve` requires `OBSEARCH_TOKEN` there; set the same value in `.env`. See the [networking caveat](../../docs/http-transport.md#networking-caveat) in the HTTP transport docs.

**Claude config is isolated by default.** `claude-config` is a named volume, so the container never sees your host `~/.claude`. The compose file documents the bind-mount alternative if you would rather share your host login.
