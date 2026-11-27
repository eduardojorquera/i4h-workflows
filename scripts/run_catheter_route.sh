#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: run_catheter_route.sh RUN_NAME [options]

Runs a headless catheter controller, records the episode and exports playback.html.
Defaults to the connected s0011 iliac-to-carotid twin and the route from the left
iliac artery to the left common carotid endpoint.

  --controller MODE         forward (default) or follow
  --patient-twin PATH       full connected patient twin
  --navigation-route PATH   exported route twin manifest
  --insertion-allowance-mm MM   route distance ahead of the initial tip (default: 120)
  --catheter-length-mm MM   total shaft length, with extra shaft on the guide rail
  --episode-steps N         simulation step limit (default: 1000)
  --carm-sweep-deg-s RATE   sweep AP to lateral at 0 to 30 degrees per simulated second
  --fluoro-device DEVICE    auto, cuda, or vulkan (default: auto)
  --no-cameras              record catheter motion without fluoroscopy
  --no-open                 export playback without opening a browser
USAGE
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  usage
  exit 0
fi
if [[ ! ${1:-} =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
  usage >&2
  exit 2
fi
run_name=$1
shift

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
twin="$root/patients_data/patient_twins/s0011_iliacs_to_carotids_pipeline_connected/patient_twin.yaml"
route="$root/../hackathon-2026-uy-isaac-for-healthcare/data/iliacs_to_carotids_pipeline/routes/left-iliac-artery__left-common-carotid-artery__endpoint/patient_twin.yaml"
controller=forward
steps=1000
fluoro_device=auto
camera_args=()
catheter_args=()
open_browser=true
while (( $# )); do
  case "$1" in
    --controller|--patient-twin|--navigation-route|--insertion-allowance-mm|--catheter-length-mm|--episode-steps|--carm-sweep-deg-s|--fluoro-device)
      if (( $# < 2 )) || [[ -z $2 || $2 == --* ]]; then
        echo "$1 requires a value" >&2
        exit 2
      fi
      ;;
  esac
  case "$1" in
    --controller) controller=$2; shift 2 ;;
    --patient-twin) twin=$2; shift 2 ;;
    --navigation-route) route=$2; shift 2 ;;
    --insertion-allowance-mm) export I4H_CATHETER_INSERTION_ALLOWANCE_MM="$2"; shift 2 ;;
    --catheter-length-mm) catheter_args=(--catheter-length-mm "$2"); shift 2 ;;
    --episode-steps) steps=$2; shift 2 ;;
    --carm-sweep-deg-s) export I4H_CATHETER_CARM_SWEEP_DEG_S="$2"; shift 2 ;;
    --fluoro-device) fluoro_device=$2; shift 2 ;;
    --no-cameras) camera_args=(--no-cameras); shift ;;
    --no-open) open_browser=false; shift ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! $steps =~ ^[0-9]+$ || ! $fluoro_device =~ ^(auto|cuda|vulkan)$ ]]; then
  echo "Expected a nonnegative step limit and a fluoroscopy device of auto, cuda or vulkan." >&2
  exit 2
fi
for manifest in "$twin" "$route"; do
  if [[ ! -f "$manifest" || ! -r "$manifest" ]]; then
    echo "Missing or unreadable manifest: $manifest" >&2
    exit 1
  fi
done
twin=$(realpath -- "$twin")
route=$(realpath -- "$route")

python="$root/arena/.venv/bin/python"
if [[ ! -x "$python" ]]; then
  echo "The Arena Python environment is missing. Run ./setup.sh in $root." >&2
  exit 1
fi
case "$controller" in
  forward) ;;
  follow)
    controller_src="$root/../hackathon-2026-uy-isaac-for-healthcare/src"
    if [[ ! -r "$controller_src/catheternav/control/controller.py" ]]; then
      echo "The follow controller requires the sibling hackathon checkout: $controller_src" >&2
      exit 1
    fi
    export PYTHONPATH="$controller_src${PYTHONPATH:+:$PYTHONPATH}"
    ;;
  *) echo "Expected --controller forward or follow, got: $controller" >&2; exit 2 ;;
esac
export I4H_CATHETER_CONTROLLER="$controller"

run_dir="$root/runs/endoluminal_navigation/$run_name"
mkdir -p -- "$(dirname -- "$run_dir")"
if ! mkdir -- "$run_dir"; then
  echo "Could not create run directory. Choose an unused run name: $run_dir" >&2
  exit 1
fi

status=0
"$root/run.sh" endoluminal_navigation --rule-based --headless \
  --patient-twin "$twin" --navigation-route "$route" --run-dir "$run_dir" \
  --episode-steps "$steps" --fluoro-device "$fluoro_device" "${camera_args[@]}" "${catheter_args[@]}" \
  --record "$controller.hdf5" --record-failures || status=$?

recording="$run_dir/$controller.hdf5"
html="$run_dir/playback.html"
if [[ ! -s "$recording" ]]; then
  echo "The simulator did not produce a recording. See $run_dir/i4h_arena.log" >&2
  exit "$((status == 0 ? 1 : status))"
fi
if ! "$python" "$root/scripts/catheter_playback.py" "$recording" --patient-twin "$twin" --output "$html"; then
  echo "Could not export playback. See $run_dir/i4h_arena.log" >&2
  exit 1
fi
if (( status != 0 )); then
  echo "Simulator exited with status $status. Playback was exported from the saved trajectory." >&2
fi
if "$open_browser" && [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]] && command -v xdg-open >/dev/null; then
  xdg-open "$html" || echo "Open playback in a browser: $html" >&2
fi
