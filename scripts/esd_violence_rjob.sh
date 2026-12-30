#!/usr/bin/env bash
# Compatibility entry point. Runs locally in the active environment.
set -euo pipefail
exec bash "$(dirname "$0")/../run_mask_after4.sh" --esd-violence "$@"
