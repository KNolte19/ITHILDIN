#!/bin/bash
#
# Weekly backup of ITHILDIN request folders.
#
# Creates a dated snapshot (requests_YYYY-MM-DD) in the backup directory. Unchanged
# files are hard-linked to the previous snapshot, so every snapshot is a complete,
# browsable copy while only new files take up extra disk space.
#
# Usage:
#   scripts/backup_requests.sh [SOURCE_DIR] [BACKUP_DIR]
#
# Defaults (can also be set via environment variables):
#   ITHILDIN_REQUESTS_DIR = $HOME/ITHILDIN/static/requests
#   ITHILDIN_BACKUP_DIR   = $HOME/ITHILDIN_backups
#   ITHILDIN_BACKUP_KEEP  = 0   (number of snapshots to keep, 0 = keep all)
#
# Install as weekly cron job (every Monday at 03:00):
#   crontab -e
#   0 3 * * 1 $HOME/ITHILDIN/scripts/backup_requests.sh

set -euo pipefail

SRC="${1:-${ITHILDIN_REQUESTS_DIR:-$HOME/ITHILDIN/static/requests}}"
DEST="${2:-${ITHILDIN_BACKUP_DIR:-$HOME/ITHILDIN_backups}}"
KEEP="${ITHILDIN_BACKUP_KEEP:-0}"

SRC="${SRC%/}"
DEST="${DEST%/}"
STAMP="$(date +%Y-%m-%d)"
SNAPSHOT="$DEST/requests_$STAMP"
PARTIAL="$SNAPSHOT.partial"
LATEST="$DEST/latest"
LOG="$DEST/backup.log"

mkdir -p "$DEST"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"
}

fail() {
    log "ERROR: $*"
    exit 1
}

# Prevent two backups from running at the same time
exec 9>"$DEST/.backup.lock"
if command -v flock >/dev/null 2>&1; then
    flock -n 9 || fail "another backup is already running"
fi

[ -d "$SRC" ] || fail "source directory not found: $SRC"

src_count=$(find "$SRC" -mindepth 1 -maxdepth 1 -type d -name 'request_*' | wc -l | tr -d ' ')

# An empty source usually means a missing mount or wrong path, not a real empty state
[ "$src_count" -gt 0 ] || fail "no request_* folders in $SRC - refusing to create an empty backup"

if [ -d "$SNAPSHOT" ]; then
    log "Snapshot $SNAPSHOT already exists, skipping"
    exit 0
fi

log "Backing up $src_count requests from $SRC to $SNAPSHOT"

rm -rf "$PARTIAL"
if [ -d "$LATEST" ]; then
    rsync -a --link-dest="$(cd "$LATEST" && pwd -P)" "$SRC/" "$PARTIAL/"
else
    rsync -a "$SRC/" "$PARTIAL/"
fi

# Verify the snapshot before making it official
dst_count=$(find "$PARTIAL" -mindepth 1 -maxdepth 1 -type d -name 'request_*' | wc -l | tr -d ' ')
if [ "$dst_count" -ne "$src_count" ]; then
    fail "snapshot has $dst_count requests but source has $src_count - keeping $PARTIAL for inspection"
fi

# Warn if requests disappeared compared to the previous snapshot
if [ -d "$LATEST" ]; then
    missing=$(comm -23 \
        <(find "$LATEST/" -mindepth 1 -maxdepth 1 -type d -name 'request_*' -exec basename {} \; | sort) \
        <(find "$PARTIAL" -mindepth 1 -maxdepth 1 -type d -name 'request_*' -exec basename {} \; | sort))
    if [ -n "$missing" ]; then
        log "WARNING: $(echo "$missing" | wc -l | tr -d ' ') requests from the previous snapshot are no longer on the server (still kept in older snapshots):"
        echo "$missing" | tee -a "$LOG"
    fi
fi

mv "$PARTIAL" "$SNAPSHOT"
ln -sfn "$(basename "$SNAPSHOT")" "$LATEST"

log "Done: $dst_count requests, $(du -sh "$SNAPSHOT" | cut -f1) (shared files counted once across snapshots)"

# Optional retention: remove the oldest snapshots beyond KEEP
if [ "$KEEP" -gt 0 ]; then
    find "$DEST" -mindepth 1 -maxdepth 1 -type d -name 'requests_????-??-??' | sort | head -n -"$KEEP" | while read -r old; do
        log "Removing old snapshot $old"
        rm -rf "$old"
    done
fi
