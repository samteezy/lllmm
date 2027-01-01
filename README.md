# LLLMM (Light LLM Mirror)

LLLMM keeps local copies of the Hugging Face models you choose, in case they change or disappear.
It runs in Docker on a NAS and checks on a schedule for files that changed.

## What it does not do

- It does not run, test, chat with or benchmark models.
- It does not convert, quantize or merge files, and does not apply LoRA adapters.
- It does not search Hugging Face or recommend models.
- It does not serve files to other tools, and does not upload.
- It does not mirror datasets or sources other than Hugging Face.
- It has no bandwidth limit and sends no notifications outside the web page.

## Install on Synology (DSM 7.2 or later)

1. In File Station, open the `docker` share (Container Manager made it) and create a folder `lllmm`.
   Inside it, create two folders: `config` and `models`.
2. In Container Manager, open Project > Create. Name it `lllmm`, set the path to
   `/volume1/docker/lllmm`, and choose to create a `docker-compose.yml`.
3. Paste the contents of [docker-compose.yml](docker-compose.yml) and set `TZ`. If your `docker`
   share is not on `volume1`, or the models go somewhere else, change the two paths. Finish the
   wizard to start it.
4. Open `http://NAS:8484`, with the name or IP address of your NAS.
5. On first run, check the folder, your default quants, and the quota, then press "Finish setup".
   Nothing downloads before this.

Then paste one or more repo names (`owner/repo`) or URLs, check the preview, and press Download.

## How model updates work

Models with high priority are checked daily. All others are checked weekly, on Sunday at 03:00.
You can change both schedules, or press "Sync now". A check missed while the NAS was off runs at
the next start, and models that could not be checked are tried again soon. Only files that changed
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

## Reading model cards

On a model's page, "View" next to a downloaded `.md`, `.txt` or `.json` file opens it in a new tab.
Images from other websites are loaded only when you select "Load external images" there.

## Where the files are

Files keep their names and folders:

```
/volume1/docker/lllmm/models/huggingface/<owner>/<repo>/<path in the repo>
```

If you chose a subfolder, it comes before `huggingface`.

To get one back, copy it with File Station or over your network share. Copy it; do not move or edit
it in place, or LLLMM reports it as missing or as a conflict.

## Password and token

Both are optional.

- `LLLMM_PASSWORD` turns on a login page. Scripts send the password as a bearer token. Without a
  password, anyone on your network can use the app.
- A Hugging Face token is needed only for gated or private repos. Set it in Settings, or with
  `HF_TOKEN`, which wins. It is never shown again, and is sent only to huggingface.co.

To change a variable, edit the compose file in the project and build the project again.

## Behind a reverse proxy

LLLMM answers to IP addresses and local names. For any other name, such as `lllmm.example.com`,
set `LLLMM_HOSTS` to that name, and have the proxy pass on the original `Host` header. Use HTTPS
and a password if the name is reachable from outside your network.

## API

Everything the web page does goes through `/api/v1`, described in
[contracts/openapi.json](contracts/openapi.json). Changes need `Content-Type: application/json`
when they have a body. This starts a check of all models:

```sh
curl -X POST http://NAS:8484/api/v1/syncs \
  -H "Authorization: Bearer $LLLMM_PASSWORD" \
  -H "Content-Type: application/json" \
  -d '{}'
```

Leave out the `Authorization` line if you have no password.

## Upgrade and back up

Back up `/volume1/docker/lllmm/config`. Stop the project first, so that the database is not in use.
It can hold your Hugging Face token, so keep the backup private.

To upgrade LLLMM, back up, then run over SSH:

```sh
cd /volume1/docker/lllmm
sudo docker compose pull
sudo docker compose up -d
```

## Logs

The container log (Container Manager > Container > lllmm > Log, or `docker logs lllmm`) shows:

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
another user. To find your IDs, turn on SSH in Control Panel > Terminal & SNMP and run `id`: from
`uid=1026(you) gid=100(users)`, `PUID` is `1026` and `PGID` is `100`.

If there is a problem, the log (Container Manager > Container > lllmm > Log) shows the user and group
ID the app runs as, and who owns the folder.

- "cannot write to /models": set `PUID` and `PGID` to a user who has read and write access to the
  folder, and build the project again. Check that the volume line does not end in `:ro`.
- "Cannot write to /config": do the same for the config folder.

LLLMM never changes the owner or permissions of anything in the model folder. If the app
now runs as another user and cannot change older files, change their permissions in File Station.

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
