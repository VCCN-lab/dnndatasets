#!/usr/bin/env bash
set -e

# Ensure USER is set to avoid whoami lookups failing for unknown UIDs
export USER=${USER:-container}

# Give matplotlib a configuration directory owned by the user running
# the container. A caller's MPLCONFIGDIR is kept; otherwise it goes
# under a writable HOME. When HOME is not writable it stays unset, and
# matplotlib warns and uses a temporary directory it removes at exit.
if [ -z "${MPLCONFIGDIR:-}" ] && [ -n "${HOME:-}" ] && [ -w "$HOME" ]; then
    export MPLCONFIGDIR="$HOME/.config/matplotlib"
fi
if [ -n "${MPLCONFIGDIR:-}" ]; then
    mkdir -p "$MPLCONFIGDIR"
fi

# Put the project environment on PATH. The container definitions
# declare it too, but Apptainer's --cleanenv replaces the environment
# the image carries, and the docs show that flag.
if [ -d "/opt/venv/bin" ]; then
    case ":$PATH:" in
        *":/opt/venv/bin:"*) ;;
        *) export PATH="/opt/venv/bin:$PATH" ;;
    esac
fi

# Exec the neurodocker startup script
exec /neurodocker/startup.sh "$@"
