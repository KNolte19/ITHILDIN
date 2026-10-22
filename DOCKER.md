# Running ITHILDIN with Docker

There are two setups. Pick the one that fits:

| | **Local** | **Server** |
|---|---|---|
| For | Your own laptop/PC, testing, private use | Linux server with an NVIDIA GPU, public use |
| Files | `compose.yaml` | `compose.yaml` + `compose.server.yaml` |
| Hardware | CPU only (works everywhere) | NVIDIA GPU |
| Python packages | `requirements.local.txt` | `requirements.server.txt` (GPU versions) |

Both save results in `./static/requests/` on your disk and run at http://127.0.0.1:8080.

> **Before building:** the model weights listed under `model_paths` in `config_loader.py` must be in your checkout. They are copied into the image.

---

## Local setup

Requires [Docker Desktop](https://docs.docker.com/get-docker/).

```bash
git clone https://github.com/KNolte19/ITHILDIN.git
cd ITHILDIN
docker compose up -d --build
```

Open http://127.0.0.1:8080. The first build takes a while (it installs R and PyTorch).

| What | Command |
|---|---|
| Stop | `docker compose down` |
| Start again | `docker compose up -d` |
| Logs | `docker compose logs -f` |
| Update | `git pull && docker compose up -d --build` |

Your results are in `static/requests/` inside the repository folder (see [What is saved](#what-is-saved-per-request)).

---

## Server setup

Requires Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html). The commands below assume the repository lives at `~/ITHILDIN` (the backup script expects that path).

### 1. Install and start (once)

```bash
cd ~
git clone https://github.com/KNolte19/ITHILDIN.git
cd ITHILDIN
echo "COMPOSE_FILE=compose.yaml:compose.server.yaml" > .env
echo "FLASK_SECRET_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(32))')" >> .env
docker compose up -d --build
```

- The `COMPOSE_FILE` line makes every `docker compose` command use the GPU setup, so you never have to type `-f compose.yaml -f compose.server.yaml`.
- The secret key protects user sessions. Without it, the logs show `WARNING: Using insecure default FLASK_SECRET_KEY!`.

Check that it runs:

```bash
docker ps
```

Look for `healthy` in the STATUS column.

### 2. Everyday commands (run inside `~/ITHILDIN`)

| What | Command |
|---|---|
| Stop | `docker compose down` |
| Start again | `docker compose up -d` |
| Logs | `docker compose logs -f` |
| Update | `git pull && docker compose up -d --build` |

The container restarts on its own after a crash or server reboot.

### 3. Make it reachable from outside

The app only listens on `127.0.0.1:8080`, so it is not reachable from the internet directly. Put a reverse proxy with HTTPS (e.g. nginx or Caddy) in front of it that forwards to `http://127.0.0.1:8080`.

---

## Saved requests

### What is saved per request

Every upload gets a 6-character ID (shown to the user in the app), and its own folder:

```
static/requests/
└── request_0036a0/
    ├── coordinates_0036a0.csv       # landmarks + species prediction for all images
    ├── coordinates_0036a0.tps       # landmarks (TPS format)
    ├── coordinates_0036a0_semi.tps  # landmarks + semilandmarks (TPS format)
    ├── sliders_0036a0.csv           # semilandmark sliders for geomorph
    ├── meta.json                    # storage consent + upload time
    └── processed/                   # per image: T01.json, T01.png, T01_raw.png, ...
```

On the server this folder is `~/ITHILDIN/static/requests/`. It is on the server's disk, not inside the container, so it is kept when you stop, update or rebuild the container.

**Storage consent:** if a user unticks the consent box, the images in `processed/` are deleted when they leave the page or after 10 minutes. The CSV, TPS and JSON results are always kept. To never delete images:

```bash
echo "ITHILDIN_TEMP_CLEANUP=0" >> .env
docker compose up -d
```

### How to get the requests

**One request, in the browser:** enter its ID under "Search Previous Results" on the start page. You can view the results and download everything as a ZIP.

**All requests, to your own computer** (run this on *your* computer, replace `user@server`):

```bash
rsync -av user@server:ITHILDIN/static/requests/ ./ithildin_requests/
```

Running it again only downloads new requests.

**One request, to your own computer:**

```bash
scp -r user@server:ITHILDIN/static/requests/request_0036a0 .
```

**Quick overview on the server:**

```bash
ls ~/ITHILDIN/static/requests | wc -l                # number of requests
du -sh ~/ITHILDIN/static/requests                    # disk usage
ls -lt ~/ITHILDIN/static/requests | head             # newest requests
```

---

## Backups (server)

`scripts/backup_requests.sh` creates one complete snapshot of `static/requests/` per run:

```
~/ITHILDIN_backups/
├── requests_2026-10-12/   # full copy
├── requests_2026-10-19/   # full copy
├── latest -> requests_2026-10-19
└── backup.log
```

- **Every snapshot is a full, normal folder.** You can open or copy any of them directly.
- **It uses little extra space.** Files that did not change are hard links to the previous snapshot, so only new requests use extra disk space.
- **Deleted requests stay safe.** If a request disappears from the server, it is still in older snapshots, and the log prints a warning listing it.
- **It refuses bad backups.** It stops with an error if the source is empty (e.g. wrong path), or if the snapshot has a different number of requests than the source. Half-finished runs are left as `requests_DATE.partial` for inspection.
- It runs at most once per day: a second run on the same day is skipped.

### 1. Test it once by hand

```bash
~/ITHILDIN/scripts/backup_requests.sh
```

Expected output ends with: `Done: <N> requests, <size>`.

### 2. Run it automatically every Monday at 03:00

```bash
(crontab -l 2>/dev/null; echo '0 3 * * 1 $HOME/ITHILDIN/scripts/backup_requests.sh') | crontab -
```

Check that the job is installed:

```bash
crontab -l
```

### 3. Check that backups are running

```bash
tail -n 20 ~/ITHILDIN_backups/backup.log
ls ~/ITHILDIN_backups
```

### Optional: keep only the last N snapshots

By default all snapshots are kept. To keep only the newest 12 (about 3 months of weekly backups), use this cron line instead:

```bash
(crontab -l 2>/dev/null; echo '0 3 * * 1 ITHILDIN_BACKUP_KEEP=12 $HOME/ITHILDIN/scripts/backup_requests.sh') | crontab -
```

### Optional: other folders

```bash
~/ITHILDIN/scripts/backup_requests.sh /path/to/requests /path/to/backups
```

An external disk or network mount is a good backup target, since a backup on the same disk does not help if that disk fails.

### Restore from a backup

All requests from the newest snapshot:

```bash
rsync -a ~/ITHILDIN_backups/latest/ ~/ITHILDIN/static/requests/
```

A single request:

```bash
cp -a ~/ITHILDIN_backups/latest/request_0036a0 ~/ITHILDIN/static/requests/
```

Restored requests can be found again in the app by their ID right away, without a restart.

### Copy the backups to your own computer

```bash
rsync -av user@server:ITHILDIN_backups/latest/ ./ithildin_backup/
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Container does not start | `docker compose logs -f` |
| `FileNotFoundError` for a `.pth` file | Model weights from `config_loader.py` are missing. Add them, then `docker compose up -d --build`. |
| GPU not used on the server | Check that `.env` contains `COMPOSE_FILE=compose.yaml:compose.server.yaml`, then rebuild with `docker compose up -d --build`. |
| Permission error on `static/requests` | `mkdir -p static/requests && chmod 777 static/requests` |
| Backup: `no request_* folders` | Wrong path or the folder is empty. Check `ls ~/ITHILDIN/static/requests`. |
| Backup: `another backup is already running` | Wait for it to finish, or check for a stuck process with `ps aux \| grep backup_requests`. |
| Out of memory | Give Docker at least 8 GB RAM. |
| Large batches time out | The timeout is 360 s, set in `entrypoint.sh`. |

Switching a machine between local and server mode needs a rebuild (`--build`), because the two setups install different packages.

### Remove the container and image

```bash
docker compose down --rmi all
```

This doesn't touch `static/requests/` or `~/ITHILDIN_backups/`, which stay on disk.
