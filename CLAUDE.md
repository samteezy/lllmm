# LLLMM

A Python 3.13 and Flask app in Docker that keeps local copies of chosen Hugging Face models.

Commands to run, test and build are in [CONTRIBUTING.md](CONTRIBUTING.md). Before you commit, run
`uv run pyright` and `uv run pytest -m "not browser and not contract" --cov`. CI needs 90% coverage.

## Code map

In `src/lllmm/`:

- `core/`: sync, download queue, scheduler, storage, file selection
- `services/`: what the web page, the API and MCP call
- `api/`, `web/`, `mcp/`: the JSON API, the pages, and the tools for AI agents
- `share/`: read-only file server for other machines, on its own port
- `providers/`: sources of models, now only Hugging Face

## Rules

- `contracts/openapi.json` defines the API. Change it together with `dto.py` and `domain.py`; a test
  compares them.
- Parts depend on `interfaces.py`. Only `container.py` knows the implementations.
- Paths in the model folder come from `core/storage.py`, which decides what is safe. User files are
  never deleted or overwritten unless the user asks or a verified new version replaces them.
- To change the database, add a numbered file in `migrations/`. Do not edit a released one.
- Never log tokens, passwords or download addresses.

## Docs

If you change a doc, or anything a user can see or configure, read
[docs/maintaining-docs.md](docs/maintaining-docs.md) and update the docs in the same change.
