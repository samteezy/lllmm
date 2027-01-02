# User guide

This guide covers the use of LLLMM after [installation and setup](installation.md).

- [Add models](#add-models)
- [Find your way around](#find-your-way-around)
- [How model updates work](#how-model-updates-work)
- [When something disappears or changes](#when-something-disappears-or-changes)
- [Choose which files to keep](#choose-which-files-to-keep)
- [Delete files and models](#delete-files-and-models)
- [Space and speed](#space-and-speed)
- [Where the files are](#where-the-files-are)
- [Serve files to other machines](#serve-files-to-other-machines)
- [API](#api)
- [Connect AI agents (MCP)](#connect-ai-agents-mcp)

## Add models

1. On the Models page, paste one or more repo names (`owner/repo`) or URLs, one per line, and press
   "Preview".
2. Check the preview. It shows the size of each model, with your default quants already ticked. You can
   tick other quants, open "Single files" to choose file by file, and set a priority.
3. Press "Download".

Gated and private repos need a [Hugging Face token](installation.md#password-and-token).

## Find your way around

- **Models** lists every model with its status, size on disk, and last and next check. You can search,
  filter and sort the list, and press "Sync all" or "Sync selected".
- **A model's page** opens when you select its name. Here you choose quants and files, set the priority
  and the block list, and solve problems such as missing or changed files.
- **Downloads** shows what is downloading and waiting. You can pause, resume, retry or cancel one
  download or all downloads of a model, and press "Move to top".
- **Activity** is the history. Filter it by level or event, or select a model to see only that one.
- **Settings** holds everything you chose at setup, and the schedules, the speed limit, the Hugging Face
  token and file serving.
- **Help** shows this guide and the installation guide, as they were for the version you run.

![Part of the Settings page, with the schedules, the speed limit and the quota](images/settings.png)

### Read model cards

On a model's page, "View" next to a downloaded `.md`, `.txt` or `.json` file opens it in a new tab.
Images from other websites are loaded only when you select "Load external images" there.

## How model updates work

Models with high priority are checked daily. All others are checked weekly, on Sunday at 03:00.
You can change both schedules, or press "Sync now". A check missed while the server was off runs
at the next start, and models that could not be checked are tried again soon. Only files that changed
are downloaded. The old file is replaced only after the new one is complete and its hash is correct.

### Priorities

A model's priority is High (checked daily), Normal or Low. Higher priorities download first. "Move to top"
on the Downloads page reorders within a priority.

## When something disappears or changes

| What happened | What LLLMM does |
|---|---|
| A file or repo is removed on Hugging Face | Marks it "Removed upstream". Your files stay. |
| A repo is deleted and made again by someone else | Marks it "Replaced upstream" and waits for you. |
| A repo is renamed | Follows the new name. |
| You changed a local file | Marks "Conflict". It is not overwritten unless you say so. |
| A local file is missing | Marks "Missing locally". You choose to download it again or block it. |
| The folder is not mounted | Stops all syncs and downloads, and shows a banner. |

LLLMM deletes model files only when you ask, or when a verified new version replaces them. If you
remove a model and its files, files you changed or put there yourself stay.

## Choose which files to keep

### Quants and files

On a model's page, tick the quants or single files to keep. They are downloaded and kept current.
Unticking one stops that, but does not delete anything.

The defaults are in Settings under "What to download". Changes to the default quants apply only to models
you add from then on. Changes to vision, draft, engram and LoRA files also apply to your other models, the
next time they are checked.

### Block list

On a model's page, add a path or a pattern such as `Old_Support/*`. Blocked files
are not downloaded.

### Engram files

Some models have a large n-gram lookup table, called an engram. Repos offer it in several precisions,
in a folder such as `engram/` or `ngram/`. Most also put a copy inside each quant, often a smaller one.

LLLMM adds one separate engram file, by default Q8_0, or BF16 if there is no Q8_0. You can change the
order in Settings. It adds none if a quant you keep already holds a table of the same size or larger.
The quant's own table is also kept, so that the quant still loads without the separate file.

These files take 10 to 400 GB. To skip them, set every Engram choice to None. If the quants in a repo
have no table of their own, one is downloaded anyway, because they do not load without it.

LLLMM only downloads the file. To use it, pass it to llama.cpp with `--ple`, or follow the README in
the repo's engram folder.

## Delete files and models

- To delete a quant or a file, press "Delete" next to it on the model's page. It is also unticked. To make
  sure that it is never downloaded again, tick "Don't download again" ("Don't download these files again" for a
  quant). That adds it to the block list.
- To stop mirroring a model, press "Remove model". Its files stay, unless you tick "Also delete files".

Kept files are listed in Settings under "Untracked model folders". "Adopt" adds the folder as a model
again, and "Delete" deletes its files.

## Space and speed

These settings are in Settings under "Downloads and space".

### Quota and free space

A download that would go over the quota is held, and a banner says so. The Downloads page shows how much
more space it needs. Nothing is deleted to get back under the quota.

"Keep free on disk" is space that downloads leave unused, 10 GB by default.

### Parallel downloads

You can run 1 to 8 downloads at the same time, 2 by default. They work on one model first, then start the
next.

### Speed limit

There is no limit unless you set one:

- "Always": one limit at all times.
- "On a schedule": a limit every day, such as 07:00 to 20:00, or on certain days, such as weekdays
  08:00 to 18:00. Outside those times there is no limit, or another one that you choose.

The limit is in Mbps (megabits per second) and is for all downloads together. 100 Mbps is 12.5 MB/s.
Changes also apply to downloads that are running. Schedules use the time zone set with `TZ`.

## Where the files are

Files keep their names and folders, inside the models folder of your compose file:

```
models/huggingface/<owner>/<repo>/<path in the repo>
```

If you chose a subfolder, it comes before `huggingface`.

To use one elsewhere, copy it. Do not move or edit it in place, or LLLMM reports it as missing or as
a conflict.

## Serve files to other machines

Other machines on your network can download the mirrored files from LLLMM, without an SMB or NFS
share. This is off by default. To turn it on, go to Settings > "Serve files to other machines":

1. Create a key for each machine and copy it. It is shown only once. You can delete a key at any time,
   and the others keep working. They are not the password of the web page.
2. Enter the IP addresses or subnets that may download, and tick "Serve files to these addresses".

Files are served on their own port, 8485. If you installed LLLMM before version 0.2.0, add this line
under `ports` in the compose file and run `docker compose up -d` again:

```yaml
      - "8485:8485"
```

Then, on the other machine:

```sh
export HF_ENDPOINT=http://SERVER:8485
export HF_TOKEN=key-of-this-machine
hf download owner/repo
```

This was tested with the `hf` command line (huggingface_hub 2.9) and with `-hf` in llama.cpp. Good to
know:

- Only complete files that passed their hash check are served. Files that you kept although they
  differ from Hugging Face are not.
- Only the `main` revision is served, and only the files that are mirrored. It has a commit ID of its
  own, not the one from Hugging Face.
- An interrupted download can be resumed.

### Allowed addresses

Allow as few addresses as you can. Single addresses are best, if your router always gives those
machines the same ones. `192.168.1.0/24` is your whole network, if its addresses start with
`192.168.1`. Never use `0.0.0.0/0`: it is everyone.

With Docker's default network, some hosts make every client appear to come from Docker's own gateway,
such as `172.17.0.1`. The list cannot tell machines apart then. The settings page shows the address
it sees for you, and the last one it refused. If that is the gateway, do one of these:

- Use the host's network: in the compose file, replace the `ports` section with `network_mode: host`.
  If port 8484 or 8485 is taken on the server, choose others with `LLLMM_PORT` and `LLLMM_SHARE_PORT`.
- Allow the gateway's address, and limit port 8485 to certain machines in the firewall of the server.
  Do not do only the first half: that allows everyone. Ports that Docker publishes can bypass firewall
  tools such as `ufw`, so check from another machine that the rule works. If it does not, see
  [Docker's firewall guide](https://docs.docker.com/engine/network/packet-filtering-firewalls/).

### HTTPS

Over plain HTTP the keys are not encrypted, so anyone who can listen in on your network can read
them. Use this only on a network you trust, or put a reverse proxy with HTTPS in front of port 8485,
and use its `https://` address as `HF_ENDPOINT`. LLLMM then sees only the proxy's address, so allow
that one and limit who can reach the proxy.

## API

Everything the web page does goes through `/api/v1`, described in
[contracts/openapi.json](../contracts/openapi.json). Changes need `Content-Type: application/json`
when they have a body. This starts a check of all models:

```sh
curl -X POST http://SERVER:8484/api/v1/syncs \
  -H "Authorization: Bearer $LLLMM_PASSWORD" \
  -H "Content-Type: application/json" \
  -d '{}'
```

Leave out the `Authorization` line if you have no password.

## Connect AI agents (MCP)

AI agents can use LLLMM as a remote [MCP](https://modelcontextprotocol.io) server, at
`http://SERVER:8484/mcp` (Streamable HTTP). It is always on, with the same password as the rest of the
app. In Claude Code, for example:

```sh
claude mcp add --transport http lllmm http://SERVER:8484/mcp \
  --header "Authorization: Bearer $LLLMM_PASSWORD"
```

Leave out the `--header` line if you have no password. Clients that can only log in with OAuth do not
work with a password.

| Agents can | Tools |
|---|---|
| Search what is mirrored | `search_models`, `search_files`, `get_model` |
| Look up and add models | `preview_models`, `get_preview`, `add_models` |
| Keep more quants or files of a model | `select_files` |
| Start a sync and follow it | `start_sync`, `get_job`, `list_downloads` |
| See problems and history | `get_status`, `list_activity` |

Agents cannot remove models, delete files, or change settings. The tools say whether they only read, so
that clients can ask you before the others run. `start_sync` is marked as destructive, because a file that
changed on Hugging Face replaces the old version here, as with every sync.

The endpoint follows MCP revision 2026-07-28, and also accepts clients of 2025-11-25 and 2025-06-18.
