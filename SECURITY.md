# Security Policy

## Reporting a vulnerability

Please report security issues **privately**, not as a public issue: use GitHub's
[Report a vulnerability](https://github.com/boyscout99/obsearch/security/advisories/new)
button on this repository. Expect a first response within a week — this is a
personal-pace project, and a quiet report beats a fast public one.

## In scope

- **Privacy-boundary bypasses.** Any way to get a private note's content, title,
  or path out of a server running the `public` profile — through any tool, any
  argument, or any stale-index path. This is the core claim of the project; see
  [Privacy model](README.md#privacy-model--threat-model).
- **Path traversal.** Reading or indexing anything outside the configured vault
  root, including via symlinks.
- **The Tier-1 network boundary.** Flaws in the HTTP/SSE transport that let an
  unintended origin reach the MCP endpoint — e.g. DNS-rebinding guard bypasses,
  `--allowed-host` being wider than documented, or a way past the
  `OBSEARCH_TOKEN` bearer check on a non-loopback bind.
- **Denial of service through note content.** A note that makes indexing or a
  single tool call cost wildly more than its size — catastrophic backtracking,
  decompression-style amplification in frontmatter, or an unbounded fan-out.
  Notes are attacker-influenced in any shared or synced vault.

## Out of scope

- **A compromised host.** Anyone with local filesystem access can read the vault
  directly; this server protects what *the model is sent*, not the machine.
- **Agent-side leaks.** A client whose own `Bash`/`Read` tools can reach the
  vault is the "second door" the README describes, and is a configuration
  concern rather than a server flaw.
- **Prompt injection carried in note content.** Notes are returned to the model
  wrapped in `BEGIN/END VAULT NOTE` markers that say they are data, and paths
  are escaped so a filename cannot forge output structure — but note text is
  **not** sanitised, and a determined instruction inside a note may still
  influence a model that chooses to follow it. Treat the vault as trusted input
  to your agent, or run it with tools that cannot act on what it reads.
