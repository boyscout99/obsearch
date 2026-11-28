# Contributing

Contributions are welcome — bug reports, retrieval-quality improvements, and
new embedding backends especially.

**Expectations, honestly stated:** this project is maintained at a personal
pace, alongside a day job. Issues and PRs may sit for a while before they get
a review. Small, focused PRs with tests get looked at first.

## Ground rules

- The privacy boundary is the load-bearing feature. Any change touching
  `privacy/`, `core/vault.py`, or the serve-time revalidation in
  `retrieval/search.py` and `server/mcp.py` needs tests proving private notes
  stay unreachable — including the "note becomes private after indexing" case.
- New tools must route every note access through `VaultService` (the single
  privacy-enforced code path). No direct filesystem reads in tool handlers.
- `serve` must never download models or block on the network at startup;
  first-run downloads belong to the `index` command only.

## Development

```bash
uv sync
uv run pytest
```
