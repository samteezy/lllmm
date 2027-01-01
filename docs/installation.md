# Installation and setup

This guide gets LLLMM running and through its first setup. After that, continue with the
[user guide](user-guide.md).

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

2. Download [docker-compose.yml](../docker-compose.yml) into it:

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
   these guides:

   ```sh
   docker compose up -d
   ```

6. Open `http://SERVER:8484`, with the name or IP address of the machine that runs Docker. On that
   machine itself, use `http://localhost:8484`.

If you use a graphical tool, such as Portainer or the container app of your NAS, create the two folders,
paste the compose file as a new stack or project, set `TZ`, and replace `./config` and `./models` with
full paths.

## First setup

The first time you open the web page, it shows four settings. Nothing downloads before you press
"Finish setup", and you can change all of them later in Settings.

![The setup page, with the models folder, the quants to keep and the storage quota](images/setup.png)

1. **Folder for the models.** `/models` is the folder you mounted in the compose file. To use a folder
   inside it, create that folder on the server, then press "Use a subfolder".
2. **Which quants to keep.** Each row keeps one quant of every model. The 1st choice is downloaded. If a
   model does not have it, the next choice is tried. Add a row to keep another quant as well.
3. **Vision, draft and engram files.** One vision and one draft file are downloaded with each model that
   has them. [Engram files](user-guide.md#engram-files) can take hundreds of GB. To skip them, set every
   Engram choice to None.
4. **Storage quota.** The most space the mirror may use. There is no limit unless you set one.

Press "Finish setup". You can now [add models](user-guide.md#add-models).

## Options in the compose file

To change one of these, edit the compose file and run `docker compose up -d` again.

| Variable | What it does |
|---|---|
| `TZ` | Your time zone, such as `Europe/London`. Schedules and logs use it. |
| `LLLMM_PASSWORD` | Asks for [this password](#password-and-token). Write a `$` as `$$`. |
| `LLLMM_HOSTS` | Extra host names to answer to, separated by commas. See [Behind a reverse proxy](#behind-a-reverse-proxy). |
| `HF_TOKEN` | [Hugging Face token](#password-and-token) for gated or private repos. |
| `LLLMM_PORT` | Port of the web page inside the container, default 8484. Change `ports` to match. |
| `LLLMM_SHARE_PORT` | The same for the port that [serves files](user-guide.md#serve-files-to-other-machines), default 8485. |
| `PUID`, `PGID` | User and group ID to run as. See [Permission errors](#permission-errors). |

## Password and token

Both are optional.

- `LLLMM_PASSWORD` turns on a login page. Scripts send the password as a bearer token. Without a
  password, anyone on your network can use the app.
- A Hugging Face token is needed only for gated or private repos. Set it in Settings, or with
  `HF_TOKEN`, which wins. It is never shown again, and is sent only to huggingface.co.

## Behind a reverse proxy

LLLMM answers to IP addresses and local names. For any other name, such as `lllmm.example.com`,
set `LLLMM_HOSTS` to that name, and have the proxy pass on the original `Host` header. Use HTTPS
and a password if the name is reachable from outside your network.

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
