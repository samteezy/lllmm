# LLLMM (Light LLM Mirror)

Models on Hugging Face can change or disappear. LLLMM keeps local copies of the ones you choose, and
keeps them current. It runs in Docker on a NAS, a home server or any other machine that stays on.

![The Models page, with a list of mirrored models and the status of each](docs/images/models.png)

## What it does

- Checks your models on a schedule, and downloads only the files that changed.
- Verifies the hash of every file before it replaces an old one.
- Keeps your copy when a file or repo is removed on Hugging Face.
- Downloads only the quants and files you want, within a storage quota and a speed limit.
- Serves the files to other machines on your network, if you turn that on.
- Has a web page, an API, and an MCP server for AI agents.

## What it does not do

- It does not run, test, chat with or benchmark models.
- It does not convert, quantize or merge files, and does not apply LoRA adapters.
- It does not search Hugging Face or recommend models.
- It does not upload. Serving the files to other machines is optional, and read-only.
- It does not mirror datasets or sources other than Hugging Face.
- It sends no notifications outside the web page.

## Documentation

- [Installation and setup](docs/installation.md): start the container, go through the first setup,
  set a password, upgrade, back up, and solve permission errors.
- [User guide](docs/user-guide.md): add models, choose files, follow downloads, serve files to other
  machines, and use the API or AI agents.
- [Contributing](CONTRIBUTING.md): run, test and build LLLMM from source.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
