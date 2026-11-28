#!/bin/bash
set -euo pipefail  # Exit on error, undefined vars, and pipeline failures
IFS=$'\n\t'       # Stricter word splitting

# Port the obsearch MCP server listens on, on the host. The only port on the
# only address outside this container that the sandbox is allowed to reach.
MCP_PORT="${MCP_PORT:-9000}"

# 1. Extract Docker DNS info BEFORE any flushing
DOCKER_DNS_RULES=$(iptables-save -t nat | grep "127\.0\.0\.11" || true)

# Flush existing rules and delete existing ipsets
iptables -F
iptables -X
iptables -t nat -F
iptables -t nat -X
iptables -t mangle -F
iptables -t mangle -X
ipset destroy allowed-domains 2>/dev/null || true

# 2. Selectively restore ONLY internal Docker DNS resolution
if [ -n "$DOCKER_DNS_RULES" ]; then
    echo "Restoring Docker DNS rules..."
    iptables -t nat -N DOCKER_OUTPUT 2>/dev/null || true
    iptables -t nat -N DOCKER_POSTROUTING 2>/dev/null || true
    echo "$DOCKER_DNS_RULES" | xargs -L 1 iptables -t nat
else
    echo "No Docker DNS rules to restore"
fi

# DNS, restricted to the resolver this container is configured to use.
#
# Allowing UDP/53 to *any* host, as this script used to, leaves the classic
# exfiltration channel wide open: DNS is a bidirectional data path, and an
# agent that has read notes through the MCP tools can encode them into query
# names sent to a nameserver the attacker controls. Every other egress rule
# here is default-deny for exactly that reason; DNS was the hole in it.
#
# Docker's embedded resolver is 127.0.0.11, reached over the loopback rules
# below. Anything else in /etc/resolv.conf is allowed by address only.
echo "Restricting DNS to the container's configured resolvers..."
resolvers=$(awk '/^nameserver/ {print $2}' /etc/resolv.conf || true)
if [ -z "$resolvers" ]; then
    echo "ERROR: No nameserver found in /etc/resolv.conf"
    exit 1
fi
while read -r resolver; do
    if [[ ! "$resolver" =~ ^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$ ]]; then
        echo "Skipping non-IPv4 resolver: $resolver"
        continue
    fi
    echo "Allowing DNS to $resolver"
    iptables -A OUTPUT -p udp -d "$resolver" --dport 53 -j ACCEPT
    iptables -A OUTPUT -p tcp -d "$resolver" --dport 53 -j ACCEPT
    iptables -A INPUT -p udp -s "$resolver" --sport 53 -j ACCEPT
done < <(echo "$resolvers")

# No blanket outbound SSH rule. `-p tcp --dport 22` to any host was a second
# unrestricted egress path — a plain TCP tunnel to anywhere, needing only a
# listener on port 22 — and nothing in the documented workflow uses it. Git
# over SSH is not needed either: the GitHub ranges added below cover HTTPS,
# which is what `gh` and `git clone https://` use. If you genuinely need SSH,
# add the specific host to the allowed-domains ipset rather than reopening the
# port to the internet.

# Allow localhost
iptables -A INPUT -i lo -j ACCEPT
iptables -A OUTPUT -o lo -j ACCEPT

# Create ipset with CIDR support
ipset create allowed-domains hash:net

# Fetch GitHub meta information and aggregate + add their IP ranges
echo "Fetching GitHub IP ranges..."
gh_ranges=$(curl -s https://api.github.com/meta)
if [ -z "$gh_ranges" ]; then
    echo "ERROR: Failed to fetch GitHub IP ranges"
    exit 1
fi

if ! echo "$gh_ranges" | jq -e '.web and .api and .git' >/dev/null; then
    echo "ERROR: GitHub API response missing required fields"
    exit 1
fi

echo "Processing GitHub IPs..."
while read -r cidr; do
    if [[ ! "$cidr" =~ ^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/[0-9]{1,2}$ ]]; then
        echo "ERROR: Invalid CIDR range from GitHub meta: $cidr"
        exit 1
    fi
    echo "Adding GitHub range $cidr"
    ipset add allowed-domains "$cidr" -exist
done < <(echo "$gh_ranges" | jq -r '(.web + .api + .git)[]' | aggregate -q)

# Resolve and add other allowed domains
for domain in \
    "registry.npmjs.org" \
    "api.anthropic.com" \
    "console.anthropic.com" \
    "claude.ai" \
    "sentry.io" \
    "statsig.anthropic.com" \
    "statsig.com" \
    "marketplace.visualstudio.com" \
    "vscode.blob.core.windows.net" \
    "update.code.visualstudio.com"; do
    echo "Resolving $domain..."
    ips=$(dig +noall +answer A "$domain" | awk '$4 == "A" {print $5}')
    if [ -z "$ips" ]; then
        # Non-fatal: a domain with no current A record (e.g. telemetry
        # endpoints that occasionally return CNAME-only/NXDOMAIN) should not
        # abort the whole firewall. Default-deny still applies to it.
        echo "WARNING: Failed to resolve $domain, skipping"
        continue
    fi

    while read -r ip; do
        if [[ ! "$ip" =~ ^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$ ]]; then
            echo "ERROR: Invalid IP from DNS for $domain: $ip"
            exit 1
        fi
        echo "Adding $ip for $domain"
        ipset add allowed-domains "$ip" -exist
    done < <(echo "$ips")
done

# Get host IP from default route
HOST_IP=$(ip route | grep default | cut -d" " -f3)
if [ -z "$HOST_IP" ]; then
    echo "ERROR: Failed to detect host IP"
    exit 1
fi

echo "Default route (Docker gateway) is: $HOST_IP"

# Resolve the host, for the obsearch MCP server running on it.
# The default route is NOT enough on its own: on Docker Desktop it is the
# *bridge* gateway (e.g. 172.17.0.1), while host.docker.internal resolves to
# the vpnkit gateway (192.168.65.254) — a different network, so it would hit
# the default-deny REJECT. Non-fatal when unresolvable: on Linux the name only
# exists with `--add-host=host.docker.internal:host-gateway`, and a sandbox
# without the host MCP server is still a working sandbox.
#
# Deliberately not added to the allowed-domains ipset: membership there means
# *every port* on that address. The host gets a port-scoped rule below instead.
echo "Resolving host.docker.internal (host MCP server)..."
host_gw=$(dig +noall +answer A host.docker.internal | awk '$4 == "A" {print $5}' | head -1 || true)
if [ -n "$host_gw" ]; then
    echo "Host reachable at $host_gw"
else
    echo "WARNING: host.docker.internal did not resolve — host MCP server unreachable"
fi

# Reach the host — and only the host, on only the MCP port.
#
# This used to allow the whole /24 the gateway sits on, in both directions.
# On a bridge network that is every other container on the host; on some
# setups it is a slice of the LAN. The sandbox needs exactly one thing from
# outside: the obsearch MCP endpoint. Grant that and nothing else.
iptables -A OUTPUT -p tcp -d "$HOST_IP" --dport "$MCP_PORT" -j ACCEPT
if [ -n "$host_gw" ] && [ "$host_gw" != "$HOST_IP" ]; then
    iptables -A OUTPUT -p tcp -d "$host_gw" --dport "$MCP_PORT" -j ACCEPT
fi

# Set default policies to DROP first
iptables -P INPUT DROP
iptables -P FORWARD DROP
iptables -P OUTPUT DROP

# First allow established connections for already approved traffic
iptables -A INPUT -m state --state ESTABLISHED,RELATED -j ACCEPT
iptables -A OUTPUT -m state --state ESTABLISHED,RELATED -j ACCEPT

# Then allow only specific outbound traffic to allowed domains
iptables -A OUTPUT -m set --match-set allowed-domains dst -j ACCEPT

# Explicitly REJECT all other outbound traffic for immediate feedback
iptables -A OUTPUT -j REJECT --reject-with icmp-admin-prohibited

echo "Firewall configuration complete"
echo "Verifying firewall rules..."
if curl --connect-timeout 5 https://example.com >/dev/null 2>&1; then
    echo "ERROR: Firewall verification failed - was able to reach https://example.com"
    exit 1
else
    echo "Firewall verification passed - unable to reach https://example.com as expected"
fi

# Verify GitHub API access
if ! curl --connect-timeout 5 https://api.github.com/zen >/dev/null 2>&1; then
    echo "ERROR: Firewall verification failed - unable to reach https://api.github.com"
    exit 1
else
    echo "Firewall verification passed - able to reach https://api.github.com as expected"
fi

# Verify the host is reachable on the MCP port and *only* on it: the narrowed
# rules above are worth nothing if they let the whole host through, and worse
# than nothing if they let nothing through.
if [ -n "$host_gw" ]; then
    if curl --connect-timeout 5 "http://$host_gw:$MCP_PORT/mcp" >/dev/null 2>&1; then
        echo "Firewall verification passed - host MCP endpoint reachable"
    else
        echo "WARNING: host MCP endpoint not reachable (is \`obsearch serve\` running?)"
    fi
    # Port 22 on the host stands in for "some other port": it must be refused.
    if curl --connect-timeout 5 "http://$host_gw:22" >/dev/null 2>&1; then
        echo "ERROR: Firewall verification failed - reached a non-MCP port on the host"
        exit 1
    else
        echo "Firewall verification passed - other host ports are blocked as expected"
    fi
fi
