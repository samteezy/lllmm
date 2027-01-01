#!/bin/sh
# Starts the app as PUID:PGID, or as the owner of the model folder. Nothing here may change the
# owner or permissions of anything in the model folder.
set -eu

CONFIG_DIR=${LLLMM_CONFIG_DIR:-/config}
MODELS_DIR=${LLLMM_MODELS_DIR:-/models}

say() {
    printf 'lllmm: %s\n' "$*" >&2
}

fail() {
    say "$*"
    exit 1
}

check_id() {
    case $2 in
        '' | *[!0-9]* | ??????????*) fail "$1 must be a number, such as 1000. It is \"$2\"." ;;
    esac
}

# Runs a command as the user the app will run as.
as_user() {
    if [ "$(id -u)" = 0 ]; then
        setpriv --reuid="$PUID" --regid="$PGID" --clear-groups "$@"
    else
        "$@"
    fi
}

writable() {
    # shellcheck disable=SC2016
    as_user sh -c '[ -w "$1" ] && [ -x "$1" ]' sh "$1"
}

# True if folder $1 is folder $2 or lies below it, whatever links or mounts lead there.
inside() {
    dir=$(cd "$1" && pwd -P) || return 1
    while :; do
        [ "$dir" -ef "$2" ] && return 0
        [ "$dir" = / ] && return 1
        dir=$(dirname "$dir")
    done
}

prepare_config() {
    mkdir -p "$CONFIG_DIR" || fail "Cannot create $CONFIG_DIR. Check the volume for it."
    if inside "$CONFIG_DIR" "$MODELS_DIR"; then
        say "$CONFIG_DIR is inside the model folder, so its owner is left as it is."
    else
        # Only the folder and the database. The folder may hold other files of yours.
        chown -h "$PUID:$PGID" "$CONFIG_DIR" || say "Could not change the owner of $CONFIG_DIR."
        find "$CONFIG_DIR" -maxdepth 1 -type f -name 'lllmm.db*' -exec chown -h "$PUID:$PGID" {} + ||
            say "Could not change the owner of the database in $CONFIG_DIR."
    fi
}

check_config() {
    writable "$CONFIG_DIR" ||
        fail "Cannot write to $CONFIG_DIR as user ID $PUID, group ID $PGID." \
            "Give that user write access to the folder."
}

check_models() {
    if [ ! -d "$MODELS_DIR" ]; then
        say "Warning: $MODELS_DIR does not exist. Check the volume for it."
    elif ! writable "$MODELS_DIR"; then
        owner=$(stat -c %u "$MODELS_DIR")
        group=$(stat -c %g "$MODELS_DIR")
        mode=$(stat -c %a "$MODELS_DIR")
        say "Warning: cannot write to $MODELS_DIR."
        say "The app runs as user ID $PUID, group ID $PGID."
        say "The folder belongs to user ID $owner, group ID $group, with permissions $mode."
        say "Give user ID $PUID write access to the folder, or set PUID and PGID to a user that has it."
        say "Also check that the volume is not read-only. lllmm starts anyway."
    fi
}

# Without PUID, the owner of the model folder is used, so that it can be written to. Not root, and
# not an ID that check_id refuses.
use_folder_owner() {
    owner=$(stat -c %u "$MODELS_DIR" 2>/dev/null) || return 0
    group=$(stat -c %g "$MODELS_DIR" 2>/dev/null) || return 0
    case $owner in 0 | ??????????*) return 0 ;; esac
    PUID=$owner
    case $group in ??????????*) ;; *) PGID=${PGID:-$group} ;; esac
    say "PUID is not set. Running as the owner of $MODELS_DIR: user ID $PUID, group ID ${PGID:-1000}."
}

if [ "$(id -u)" = 0 ]; then
    [ -n "${PUID:-}" ] || use_folder_owner
    PUID=${PUID:-1000}
    check_id PUID "$PUID"
    if [ "$PUID" -eq 0 ]; then
        PGID=${PGID:-0}
        say "Warning: PUID is 0, so lllmm runs as root. A normal user is safer."
    else
        PGID=${PGID:-1000}
    fi
    check_id PGID "$PGID"
    prepare_config
    check_config
    check_models
    export HOME="$CONFIG_DIR"
    exec setpriv --reuid="$PUID" --regid="$PGID" --clear-groups "$@"
fi

# Started as another user, for example with "user:" in the compose file. PUID and PGID do nothing.
PUID=$(id -u)
PGID=$(id -g)
mkdir -p "$CONFIG_DIR" 2>/dev/null || true
check_config
check_models
export HOME="$CONFIG_DIR"
exec "$@"
