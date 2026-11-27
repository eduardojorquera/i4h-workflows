#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$repo_root/arena/.venv"

nvrtc_lib="$(find "$venv" -path '*/omni.hydra.rtx-*/bin/deps/libnvrtc.so' -print -quit)"
cuda_header="$(find "$venv" -path '*/omni.rtx.spg-*/deps/cuda/include/cuda_runtime.h' -print -quit)"
if [[ ! -f "$nvrtc_lib" || ! -f "$cuda_header" ]]; then
    printf '%s\n' 'Could not locate the Isaac Sim bundled NVRTC library and CUDA headers.' >&2
    exit 1
fi

cuda_root="$(mktemp -d "${TMPDIR:-/tmp}/i4h-cuda.XXXXXX")"
trap 'rm -f -- "$cuda_root/lib" "$cuda_root/lib64" "$cuda_root/include"; rmdir -- "$cuda_root"' EXIT
ln -s "$(dirname "$nvrtc_lib")" "$cuda_root/lib"
ln -s "$(dirname "$nvrtc_lib")" "$cuda_root/lib64"
ln -s "$(dirname "$cuda_header")" "$cuda_root/include"

CUDA_PATH="$cuda_root" \
LD_LIBRARY_PATH="$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$repo_root/run.sh" "$@"
