# LLLMM (Light LLM Mirror)

Models on Hugging Face can change or disappear. LLLMM keeps local copies of the ones you choose, and
keeps them current. Run it on a NAS, a home server, or any other machine with Docker.

![The Models page, with a list of mirrored models and the status of each](docs/images/models.png)

## What it does

- Download LLMs in any quantization format, and only the quants and files you prefer.
- Get updates to models automatically with verified hashes.
- Keeps your copy when a file or repo is removed on Hugging Face.
- Set storage quotas and schedule driven speed limits to reserve bandwidth.
- Serves the files to other machines on your network with a HuggingFace-compatible endpoint.
- Has a user-friendly web page, an API, and an MCP server for AI agents to help manage your LLMs.

## Documentation

- [Installation and setup](docs/installation.md): start the container, go through the first setup,
  set a password, upgrade, back up, and solve permission errors.
- [User guide](docs/user-guide.md): add models, choose files, follow downloads, serve files to other
  machines, and use the API or AI agents.
- [Contributing](CONTRIBUTING.md): run, test and build LLLMM from source.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
