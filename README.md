# LLLMM (Light LLM Mirror)

LLLMM keeps local copies of the Hugging Face models you choose, in case they change or disappear.
It runs in Docker on a NAS, a home server or any other machine that stays on, and checks on a
schedule for files that changed.

![The Models page, with a list of mirrored models and the status of each](docs/images/models.png)

## What it does not do

- It does not run, test, chat with or benchmark models.
- It does not convert, quantize or merge files, and does not apply LoRA adapters.
- It does not search Hugging Face or recommend models.
- It does not upload. Serving the files to other machines is optional, and read-only.
- It does not mirror datasets or sources other than Hugging Face.
- It sends no notifications outside the web page.

## Install

You need [Docker](https://docs.docker.com/engine/install/) with Compose, and enough disk space for the
models you want to keep.

1. Create a folder for LLLMM, with a `config` and a `models` folder inside. Do this as your normal
   user, not as root, because LLLMM runs as the owner of the `models` folder:

   ```sh
   mkdir -p lllmm/config lllmm/models
   cd lllmm
   ```

   If you only have root, also run `chown 1000:1000 models`.

2. Download [docker-compose.yml](docker-compose.yml) into it:

   ```sh
   curl -fLO https://raw.githubusercontent.com/samteezy/lllmm/main/docker-compose.yml
   ```

3. Edit the file and set `TZ` to your time zone. To keep the models somewhere else, such as a larger
   disk, change `./models` to the full path of that folder. Create that folder first, and make sure
   your user owns it.
4. There is no password by default. If people you do not trust can reach this machine, and always if
   it has a public address, set `LLLMM_PASSWORD` in the file. Do not rely on a firewall such as `ufw`:
   ports that Docker publishes can bypass it.
5. Start it. If Docker needs root on your system, put `sudo` in front of every `docker` command in
   this README:

   ```sh
   docker compose up -d
   ```

6. Open `http://SERVER:8484`, with the name or IP address of the machine that runs Docker. On that
   machine itself, use `http://localhost:8484`.
7. On first run, check the folder, your default quants, and the quota, then press "Finish setup".
   Nothing downloads before this.

If you use a graphical tool, such as Portainer or the container app of your NAS, create the two folders,
paste the compose file as a new stack or project, set `TZ`, and replace `./config` and `./models` with
full paths.

![The setup page, with the models folder, the quants to keep and the storage quota](docs/images/setup.png)

Then paste one or more repo names (`owner/repo`) or URLs, check the preview, and press Download.

## How model updates work

Models with high priority are checked daily. All others are checked weekly, on Sunday at 03:00.
You can change both schedules, or press "Sync now". A check missed while the server was off runs
at the next start, and models that could not be checked are tried again soon. Only files that changed
are downloaded. The old file is replaced only after the new one is complete and its hash is correct.

## Engram files

Some models have a large n-gram lookup table, called an engram. Repos offer it in several precisions,
in a folder such as `engram/` or `ngram/`. Most also put a copy inside each quant, often a smaller one.

LLLMM adds one separate engram file, by default Q8_0, or BF16 if there is no Q8_0. You can change the
order in Settings. It adds none if a quant you keep already holds a table of the same size or larger.
The quant's own table is also kept, so that the quant still loads without the separate file.

These files take 10 to 400 GB. To skip them, set every Engram choice to None. If the quants in a repo
have no table of their own, one is downloaded anyway, because they do not load without it.

LLLMM only downloads the file. To use it, pass it to llama.cpp with `--ple`, or follow the README in
the repo's engram folder.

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

## Quota, block list and priorities

- Quota: a download that would go over it is held, and a banner says how much more it needs.
  Nothing is deleted to get back under the quota.
- Block list: on a model's page, add a path or a pattern such as `Old_Support/*`. Blocked files
  are not downloaded.
- Priorities: High (checked daily), Normal and Low. "Move to top" reorders within a priority.
- Parallel downloads: 1 to 8, default 2. They work on one model first, then start the next.

## Settings

Everything you chose at setup can be changed later in Settings, along with the schedules, the speed
limit and the Hugging Face token.

![Part of the Settings page, with the schedules, the speed limit and the quota](docs/images/settings.png)

## Download speed limit

There is no limit unless you set one, in Settings under "Downloads and space":

- "Always": one limit at all times.
- "On a schedule": a limit every day, such as 07:00 to 20:00, or on certain days, such as weekdays
  08:00 to 18:00. Outside those times there is no limit, or another one that you choose.

The limit is in Mbps (megabits per second) and is for all downloads together. 100 Mbps is 12.5 MB/s.
Changes also apply to downloads that are running. Schedules use the time zone set with `TZ`.

## Reading model cards

On a model's page, "View" next to a downloaded `.md`, `.txt` or `.json` file opens it in a new tab.
Images from other websites are loaded only when you select "Load external images" there.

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

## Password and token

Both are optional.

- `LLLMM_PASSWORD` turns on a login page. Scripts send the password as a bearer token. Without a
  password, anyone on your network can use the app.
- A Hugging Face token is needed only for gated or private repos. Set it in Settings, or with
  `HF_TOKEN`, which wins. It is never shown again, and is sent only to huggingface.co.

To change a variable, edit the compose file and run `docker compose up -d` again.

## Behind a reverse proxy

LLLMM answers to IP addresses and local names. For any other name, such as `lllmm.example.com`,
set `LLLMM_HOSTS` to that name, and have the proxy pass on the original `Host` header. Use HTTPS
and a password if the name is reachable from outside your network.

## API

Everything the web page does goes through `/api/v1`, described in
[contracts/openapi.json](contracts/openapi.json). Changes need `Content-Type: application/json`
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

## Upgrade and back up

Back up the `config` folder. Run `docker compose stop` first, so that the database is not in use, and
`docker compose up -d` after. It can hold your Hugging Face token, so keep the backup private.

To upgrade LLLMM, back up, then run in the folder of the compose file:

```sh
docker compose pull
docker compose up -d
```

In a graphical tool, stop the stack or project to back up. To upgrade, pull the new image and deploy
it again.

## Logs

The container log (`docker logs lllmm`) shows:

- the version, folders and user at startup, and why syncs and downloads are on hold, if they are
- every entry of the Activity page
- each job, model check, download and retry, with the technical reason when one fails
- each change made through the web page or the API, and refused or failed requests
- the full details of unexpected errors

Times use `TZ`. Tokens, passwords and download addresses are not logged. Model names, file names
and the IP addresses of clients are, so look through a log before you post it.

## Permission errors

LLLMM runs as the user who owns the models folder, so normally there is nothing to set. If root owns
the folder, it runs as user ID 1000, group ID 1000. That is usually the case when you mount a whole
shared folder, or when Docker created the folder. `PUID` and `PGID` in the compose file choose
another user. To find your IDs, run `id` on the server: from `uid=1000(you) gid=1000(you)`, `PUID` is
`1000` and `PGID` is `1000`.

If there is a problem, the log (`docker logs lllmm`) shows the user and group ID the
app runs as, and who owns the folder.

- "cannot write to /models": set `PUID` and `PGID` to a user who has read and write access to the
  folder, and run `docker compose up -d` again. Check that the volume line does not end in `:ro`.
- "Cannot write to /config": do the same for the config folder.

LLLMM never changes the owner or permissions of anything in the model folder. If the app
now runs as another user and cannot change older files, change their permissions yourself.

## Development

You need [uv](https://docs.astral.sh/uv/). Python 3.13 is used.

```sh
uv sync
uv run pyright
uv run pytest -m "not browser and not contract" --cov
uv run pytest -m contract

uv run playwright install chromium
uv run pytest -m browser

mkdir -p data/config data/models
LLLMM_CONFIG_DIR=data/config LLLMM_MODELS_DIR=data/models uv run lllmm
```

To build and test the image:

```sh
docker build -t lllmm:dev .
python3 tests/docker/smoke.py lllmm:dev
```

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
