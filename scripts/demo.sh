#!/usr/bin/env bash
set -euo pipefail

exec "${PYTHON:-python}" -m fedlora.demos "$@"
