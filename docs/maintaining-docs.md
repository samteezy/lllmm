# Maintaining the docs

## What goes where

| File | Purpose | Keep out |
|---|---|---|
| `README.md` | Says what LLLMM is and why to use it, and links to the docs | Instructions, settings, details |
| `docs/installation.md` | From nothing to a finished setup, and running the container: compose options, access, upgrades, logs, permissions | Daily use |
| `docs/user-guide.md` | Everything you do in the running app, and the API and MCP | Container setup |
| `CONTRIBUTING.md` | Commands to run, test and build from source | Anything for users |
| `CLAUDE.md` | The little that an agent needs in every session | Anything the code or another doc already says |

## What to update

| If you change | Update |
|---|---|
| An environment variable, port or volume | `docker-compose.yml`, and the options table in `docs/installation.md` |
| The setup page | "First setup" in `docs/installation.md` |
| A setting, or its default | Its section in `docs/user-guide.md` |
| A new guide for users | `_FILES` in `src/lllmm/web/guides.py`, `pyproject.toml`, `.dockerignore`, and the list in `README.md` |
| A page, button, status or behavior | The section in `docs/user-guide.md` that names it |
| An MCP tool | The tools table in `docs/user-guide.md` |
| A log message, or the entrypoint | "Logs" or "Permission errors" in `docs/installation.md` |
| A development command | `CONTRIBUTING.md` |
| What LLLMM can or cannot do | The lists in `README.md` |

## Rules

- State each fact in one place, and link to it from elsewhere.
- Check every statement against the code. Copy button and field names exactly from
  `src/lllmm/web/templates/`.
- Describe how the app works now, not what changed. Mention a version only if an older installation needs
  an extra step.
- Use short sentences and plain words. Say what the reader should do, and what happens then.
- Use examples that fit any host: `SERVER`, `owner/repo`, `lllmm.example.com`. Do not write for one brand of
  NAS.
- The installation guide and the user guide are also shown on the Help page of the app, by
  `src/lllmm/web/guides.py`. Use plain Markdown in them, because raw HTML is shown as text. Link to other
  files with relative paths. `tests/unit/test_guides.py` checks the links, anchors and images.
- If you rename a heading, search for links to its anchor. Add new sections of the user guide to the list at
  its top.
- If a screenshot in `docs/images/` no longer matches the page, replace it under the same name. If you
  cannot, say so in the pull request.
- Keep `README.md` in the root. The package build and the `Dockerfile` use it.
