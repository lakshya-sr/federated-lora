#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output=${1:-outputs/client-arm64}
profile=${2:-full}
mkdir -p -- "$output"
output=$(cd -- "$output" && pwd)
export PEX_ROOT=${PEX_ROOT:-"$output/pex-cache"}

mkdir -p "$output/wheels"
torch="$output/wheels/torch-2.15.0+cpu-cp313-cp313-manylinux_2_28_aarch64.whl"
runtime="$output/python-3.13.18-arm64.tar.gz"
manifest="$script_dir/arm64.lift.toml"

fetch() {
  local path=$1 url=$2 hash=$3
  if [[ ! -f "$path" ]]; then
    curl --fail --location --retry 4 --continue-at - --output "$path.partial" "$url"
    printf '%s  %s\n' "$hash" "$path.partial" | sha256sum --check --status
    mv -- "$path.partial" "$path"
  fi
  printf '%s  %s\n' "$hash" "$path" | sha256sum --check
}

case "$profile" in
  full)
    fetch "$torch" \
      'https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp313-cp313-manylinux_2_28_aarch64.whl' \
      ab35875b15ac536a645e165b296300fed71df7b4f2ddbae40c725ab08f0a5e78
    requirements=(--requirement "$script_dir/runtime-requirements.txt" "$torch")
    archive=fedlora-client-linux-arm64.tar
    ;;
  stories-llama)
    requirements=(numpy==2.5.5 tokenizers==0.22.2 huggingface-hub==0.36.2)
    archive=fedlora-stories-llama-client-linux-arm64.tar
    # Use the portable OpenBLAS kernel by default in the lightweight release.
    cp -- "$manifest" "$output/stories-llama.lift.toml"
    manifest="$output/stories-llama.lift.toml"
    printf '\n[lift.commands.env.default]\nOPENBLAS_CORETYPE = "ARMV8"\n' >> "$manifest"
    ;;
  *)
    printf 'Unknown client profile: %s\n' "$profile" >&2
    exit 2
    ;;
esac

fetch "$runtime" \
  'https://github.com/astral-sh/python-build-standalone/releases/download/20261201/cpython-3.13.18%2B20261201-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz' \
  13df21530cd9a7b6eb08dc9ee3d8a20ddfc68bf4ab8b06c209d026d59a893291

"${PYTHON:-python3}" "$script_dir/arm64_platform.py" > "$output/arm64-platform.json"
"${PYTHON:-python3}" -m pex \
  --complete-platform "$output/arm64-platform.json" \
  --no-build \
  --find-links "$output/wheels" \
  --sources-directory "$script_dir/.." \
  --entry-point fedlora.distributed.client \
  --output-file "$output/client.pex" \
  "${requirements[@]}"

"${SCIENCE:-science}" lift --file "python.tar.gz=$runtime" --file "client.pex=$output/client.pex" \
  build --no-use-platform-suffix --dest-dir "$output" "$manifest"
tar -C "$output" -cf "$output/$archive" fedlora-client
