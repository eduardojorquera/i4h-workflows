#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export recorded catheter positions to a standalone browser playback."""

import argparse
import base64
import io
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from i4h_arena.medical.vessel_deformation import length_scale_from_affine
from i4h_common.navigation_route import FOLLOWER_MODES, navigation_route_for_twin
from i4h_common.patient_twin import PatientTwin

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Catheter playback</title>
<style>
body { margin: 0 auto; max-width: 1100px; padding: 1rem; background: #101921; color: #eaf2f6;
       font: 16px system-ui, sans-serif }
.views { display: grid; grid-template-columns: minmax(0, 1fr); gap: 1rem }
.views.with-fluoroscopy { grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr) }
@media (max-width: 720px) {
  .views.with-fluoroscopy { grid-template-columns: minmax(0, 1fr) }
}
figure { margin: 0 }
figcaption { margin: .4rem 0 }
.detector { position: relative; overflow: hidden; border-radius: 8px; background: #080d11 }
#fluoroscopy-image { width: 100%; height: auto; display: block }
#fluoroscopy-overlay { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none }
#vessel-view { width: 100%; height: min(68vh, 620px); display: block; background: #172530;
         border-radius: 8px; touch-action: none; cursor: grab }
.zoom-controls { display: flex; gap: .5rem; margin-top: .5rem }
.controls { display: flex; align-items: center; gap: .75rem; margin-top: 1rem }
input[type=range] { flex: 1; min-width: 3rem }
.follower { margin-top: .75rem; padding: .65rem .8rem; border-radius: 8px; background: #172530 }
.follower strong { color: #ffc15e }
.follower output { margin-left: .75rem; font-variant-numeric: tabular-nums }
.options { display: flex; flex-wrap: wrap; gap: .75rem; margin-top: .75rem }
</style>
<h1>Catheter playback</h1>
<p>Drag to rotate the vessel view and scroll to zoom. The red marker is the catheter tip and amber marks the goal.</p>
<div class="views">
<section aria-label="Vessel view">
<canvas id="vessel-view" aria-label="Recorded catheter trajectory in the reference vessel geometry"></canvas>
<div class="zoom-controls" role="group" aria-label="Vessel view zoom">
<button id="vessel-zoom-in" type="button">Zoom in</button>
<button id="vessel-zoom-out" type="button">Zoom out</button>
<button id="vessel-zoom-fit" type="button">Fit view</button>
</div>
</section>
<figure id="fluoroscopy" hidden>
<figcaption>Fluoroscopy</figcaption>
<div class="detector">
<img id="fluoroscopy-image" alt="Recorded fluoroscopy frame">
<canvas id="fluoroscopy-overlay" aria-hidden="true"></canvas>
</div>
</figure>
</div>
<div class="controls">
<button id="play">Play</button>
<input id="frame" type="range" min="0" value="0" aria-label="Playback frame">
<output id="time"></output>
<label>Speed <select id="speed">
<option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option>
</select></label>
</div>
<div id="follower" class="follower" hidden>
<strong>Follower</strong><output id="follower-state" aria-live="off"></output>
</div>
<div class="options">
<label><input id="rail-colors" type="checkbox"> Black shaft outside the inlet</label>
<label id="tracking-option" hidden><input id="tracking" type="checkbox"> Fluoroscopy catheter tracking</label>
<label id="centerlines-option" hidden><input id="centerlines" type="checkbox"> Fluoroscopy centerlines</label>
</div>
<script>
const { vessels, edges, radii, frames, goal, fps, fluoroscopy, inlet, follower } = __PLAYBACK_DATA__;
const followerPanel = document.querySelector("#follower");
const followerState = document.querySelector("#follower-state");
followerPanel.hidden = !follower;
const canvas = document.querySelector("#vessel-view");
const ctx = canvas.getContext("2d");
const zoomIn = document.querySelector("#vessel-zoom-in");
const zoomOut = document.querySelector("#vessel-zoom-out");
const zoomFit = document.querySelector("#vessel-zoom-fit");
const play = document.querySelector("#play");
const frame = document.querySelector("#frame");
const time = document.querySelector("#time");
const speed = document.querySelector("#speed");
frame.max = frames.length - 1;
const fluoroscopyImage = document.querySelector("#fluoroscopy-image");
const overlay = document.querySelector("#fluoroscopy-overlay");
const detector = overlay.getContext("2d");
const railColors = document.querySelector("#rail-colors");
const tracking = document.querySelector("#tracking");
const centerlines = document.querySelector("#centerlines");
if (fluoroscopy) {
  document.querySelector("#fluoroscopy").hidden = false;
  document.querySelector(".views").classList.add("with-fluoroscopy");
  document.querySelector("#tracking-option").hidden = !fluoroscopy.catheter_uv;
  document.querySelector("#centerlines-option").hidden = !fluoroscopy.centerline_uv;
  overlay.width = fluoroscopy.width;
  overlay.height = fluoroscopy.height;
  fluoroscopyImage.onload = () => drawDetectorOverlay(Math.floor(cursor));
}
let displayedFluoroscopy = -1;

const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
for (const points of [vessels, ...frames]) {
  for (const point of points) {
    for (let axis = 0; axis < 3; axis++) {
      min[axis] = Math.min(min[axis], point[axis]);
      max[axis] = Math.max(max[axis], point[axis]);
    }
  }
}
const center = min.map((v, i) => (v + max[i]) / 2);
const extent = Math.hypot(...max.map((v, i) => v - min[i])) || 1;
let yaw = 0.55, pitch = 0.35, cursor = 0, last = null, animation = null;

const maxZoom = 12;
let vesselZoom = 1;
let zoomOffsetX = 0, zoomOffsetY = 0;

function zoomVessel(requested, x = 0, y = 0) {
  const nextZoom = Math.max(1, Math.min(maxZoom, requested));
  const ratio = nextZoom / vesselZoom;
  zoomOffsetX = nextZoom === 1 ? 0 : x + (zoomOffsetX - x) * ratio;
  zoomOffsetY = nextZoom === 1 ? 0 : y + (zoomOffsetY - y) * ratio;
  vesselZoom = nextZoom;
  zoomIn.disabled = vesselZoom >= maxZoom;
  zoomOut.disabled = zoomFit.disabled = vesselZoom <= 1;
  draw();
}

function inletDistance(point) {
  return point.reduce((sum, value, axis) => sum + (value - inlet.origin[axis]) * inlet.inward[axis], 0);
}

function drawCatheter(rod, project) {
  const inside = new Path2D(), outside = new Path2D();
  function segment(path, a, b) {
    path.moveTo(...project(a));
    path.lineTo(...project(b));
  }
  let onRail = railColors.checked && inletDistance(rod[0]) < 0;
  for (let i = 1; i < rod.length; i++) {
    const a = rod[i - 1], b = rod[i];
    if (!onRail) {
      segment(inside, a, b);
      continue;
    }
    const db = inletDistance(b);
    if (db < 0) {
      segment(outside, a, b);
      continue;
    }
    const da = inletDistance(a);
    const t = da / (da - db);
    const crossing = a.map((value, axis) => value + t * (b[axis] - value));
    segment(outside, a, crossing);
    segment(inside, crossing, b);
    onRail = false;
  }
  ctx.lineWidth = 4;
  ctx.strokeStyle = "#91a3ad";
  ctx.stroke(outside);
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#000";
  ctx.stroke(outside);
  ctx.strokeStyle = "#fff";
  ctx.stroke(inside);
}

function drawDetectorOverlay(index) {
  const w = overlay.width, h = overlay.height;
  detector.clearRect(0, 0, w, h);
  if (!fluoroscopyImage.complete || !fluoroscopyImage.naturalWidth) return;
  const extent = Math.max(w, h);
  function segment(a, b) {
    if (!a[2] || !b[2] || Math.hypot((a[0] - b[0]) * w, (a[1] - b[1]) * h) > 4 * extent) return;
    detector.moveTo(a[0] * w, a[1] * h);
    detector.lineTo(b[0] * w, b[1] * h);
  }
  function dot(point, radius, color) {
    const [u, v, valid] = point;
    if (!valid || u < 0 || u >= 1 || v < 0 || v >= 1) return;
    detector.beginPath();
    detector.arc(u * w, v * h, radius, 0, 2 * Math.PI);
    detector.fillStyle = color;
    detector.fill();
  }
  detector.lineCap = "round";
  if (centerlines.checked && fluoroscopy.centerline_uv) {
    const points = fluoroscopy.centerline_uv[index];
    detector.beginPath();
    for (const [a, b] of edges) segment(points[a], points[b]);
    detector.lineWidth = Math.max(1, extent / 256);
    detector.strokeStyle = "#40dcef";
    detector.stroke();
  }
  if (tracking.checked && fluoroscopy.catheter_uv) {
    const points = fluoroscopy.catheter_uv[index];
    detector.beginPath();
    for (let i = 1; i < points.length; i++) segment(points[i - 1], points[i]);
    const green = "#60ff40";
    detector.lineWidth = Math.max(1.5, extent / 160);
    detector.strokeStyle = green;
    detector.stroke();
    for (const point of points) dot(point, Math.max(1.5, extent / 128), green);
    let tipIndex = points.length - 1;
    while (tipIndex >= 0 && !points[tipIndex][2]) tipIndex--;
    const tip = points[tipIndex];
    if (tip) {
      const radius = Math.max(3, extent / 85);
      dot(tip, radius + 1, "#102010");
      dot(tip, radius, green);
      dot(tip, radius / 3, "#f5fff5");
    }
  }
}

function draw() {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const dpr = devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  ctx.scale(dpr, dpr);
  const scale = vesselZoom * 0.88 * Math.min(width, height) / extent;
  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch), sinP = Math.sin(pitch);
  function project(point) {
    const [x, y, z] = point.map((v, i) => v - center[i]);
    return [width / 2 + zoomOffsetX + scale * (x * cosY - y * sinY),
            height / 2 + zoomOffsetY - scale * (z * cosP + (x * sinY + y * cosY) * sinP)];
  }
  function dot(point, color, radius) {
    const [x, y] = project(point);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
  }
  const projected = vessels.map(project);
  ctx.lineCap = "round";
  ctx.strokeStyle = "#32647c";
  for (const [a, b] of edges) {
    ctx.beginPath();
    ctx.moveTo(...projected[a]);
    ctx.lineTo(...projected[b]);
    ctx.lineWidth = Math.max(1, (radii[a] + radii[b]) * scale);
    ctx.stroke();
  }
  if (goal) dot(goal, "#ffc15e", 5);
  const index = Math.floor(cursor);
  const rod = frames[index];
  drawCatheter(rod, project);
  dot(rod[rod.length - 1], "#ff6b6b", 4);
  if (fluoroscopy) {
    const imageIndex = fluoroscopy.frame_indices[index];
    if (imageIndex !== displayedFluoroscopy) {
      fluoroscopyImage.src = "data:image/jpeg;base64," + fluoroscopy.images[imageIndex];
      displayedFluoroscopy = imageIndex;
    }
    drawDetectorOverlay(index);
  }
  if (follower) {
    const state = follower[index];
    if (state) {
      const labels = [state.mode];
      if (state.attempt !== null) labels.push("Recovery attempts " + state.attempt);
      if (state.arc_m !== null) labels.push("Route " + (state.arc_m * 1000).toFixed(1) + " mm");
      if (state.lateral_m !== null) labels.push("Lateral " + (state.lateral_m * 1000).toFixed(1) + " mm");
      if (state.distance_m !== null) labels.push("Target " + (state.distance_m * 1000).toFixed(1) + " mm");
      followerState.textContent = labels.join(" · ");
    } else {
      followerState.textContent = "State unavailable for this frame";
    }
  }
  frame.value = index;
  time.value = ((index + 1) / fps).toFixed(2) + " s";
}
function animate(now) {
  if (last !== null) cursor = Math.min(frames.length - 1, cursor + (now - last) * fps * Number(speed.value) / 1000);
  last = now;
  draw();
  if (cursor >= frames.length - 1) {
    animation = null;
    play.textContent = "Replay";
    return;
  }
  animation = requestAnimationFrame(animate);
}
play.onclick = () => {
  if (animation !== null) {
    cancelAnimationFrame(animation);
    animation = null;
    play.textContent = "Play";
    return;
  }
  if (cursor >= frames.length - 1) cursor = 0;
  last = null;
  play.textContent = "Pause";
  animation = requestAnimationFrame(animate);
};
railColors.onchange = tracking.onchange = centerlines.onchange = draw;
frame.oninput = () => { cursor = Number(frame.value); last = null; draw(); };
zoomIn.onclick = () => zoomVessel(vesselZoom * 1.25);
zoomOut.onclick = () => zoomVessel(vesselZoom / 1.25);
zoomFit.onclick = () => zoomVessel(1);
zoomOut.disabled = zoomFit.disabled = true;
canvas.addEventListener("wheel", (event) => {
  if (event.ctrlKey || event.metaKey) return;
  event.preventDefault();
  const bounds = canvas.getBoundingClientRect();
  const x = event.clientX - bounds.left - bounds.width / 2;
  const y = event.clientY - bounds.top - bounds.height / 2;
  const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? bounds.height : 1);
  zoomVessel(vesselZoom * Math.exp(-delta / 500), x, y);
}, { passive: false });
canvas.onpointerdown = (event) => canvas.setPointerCapture(event.pointerId);
canvas.onpointermove = (event) => {
  if (!canvas.hasPointerCapture(event.pointerId)) return;
  yaw += event.movementX * 0.01;
  pitch += event.movementY * 0.01;
  draw();
};
new ResizeObserver(draw).observe(canvas);
</script>
</html>
"""


def encode_fluoroscopy(frames: h5py.Dataset, frame_count: int) -> dict[str, object]:
    """Encode the recorded RGB frames and reuse consecutive identical images."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("Fluoroscopy must be recorded as RGB uint8 frames.")
    if len(frames) != frame_count:
        raise ValueError(
            f"Cannot sync fluoroscopy: {len(frames)} images for {frame_count} catheter frames."
        )

    images: list[str] = []
    frame_indices: list[int] = []
    previous = None
    for frame in frames:
        if not np.array_equal(frame, previous):
            buffer = io.BytesIO()
            Image.fromarray(frame).save(buffer, format="JPEG", quality=90)
            images.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
            previous = frame
        frame_indices.append(len(images) - 1)
    return {
        "images": images,
        "frame_indices": frame_indices,
        "width": frames.shape[2],
        "height": frames.shape[1],
    }


def read_projection(dataset: h5py.Dataset, frame_count: int, point_count: int) -> list:
    """Load normalized detector coordinates and clear any missing-frame rows."""
    if dataset.shape != (frame_count, point_count, 3):
        raise ValueError(f"Unexpected overlay shape for {dataset.name}: {dataset.shape}")
    values = dataset[:]
    valid = np.isfinite(values).all(axis=-1) & (values[..., 2] > 0)
    values[~valid] = 0
    return values.astype(np.float64).round(4).tolist()


def read_follower(demo: h5py.Group, frame_count: int) -> list | None:
    """Read follower telemetry in action order, retaining missing-frame rows."""
    if "diagnostics/follower_mode" not in demo:
        return None

    def column(name: str) -> list[float | None]:
        dataset = demo.get(f"diagnostics/{name}")
        if dataset is None:
            return [None] * frame_count
        if dataset.shape != (frame_count,):
            raise ValueError(f"Cannot sync {name} with {frame_count} catheter frames.")
        return [float(value) if np.isfinite(value) else None for value in dataset[:]]

    rows = []
    for mode, attempt, arc, lateral, distance in zip(
        column("follower_mode"), column("follower_attempt"), column("follower_arc_m"),
        column("follower_lateral_m"), column("tip_target_distance_m"), strict=True,
    ):
        if mode is None or not mode.is_integer() or not 0 <= mode < len(FOLLOWER_MODES):
            rows.append(None)
            continue
        rows.append({
            "mode": FOLLOWER_MODES[int(mode)].replace("_", " ").capitalize(),
            "attempt": int(attempt) if attempt is not None else None,
            "arc_m": arc,
            "lateral_m": lateral,
            "distance_m": distance,
        })
    return rows


def export_playback(recording: Path, manifest: Path, output: Path, episode: int) -> None:
    twin = PatientTwin.load(manifest)
    centerline = twin.centerline()
    if centerline is None or centerline.radii_mm is None:
        raise ValueError("The patient twin must include centerline points, edges, and radii.")
    with h5py.File(recording, "r") as dataset:
        demo = dataset.get(f"data/demo_{episode}")
        points = demo.get("diagnostics/catheter_points_world_m") if demo is not None else None
        if points is None:
            raise ValueError(f"No recorded catheter trajectory in demo_{episode}. Record with --rule-based.")
        frames = points[:]
        if frames.ndim != 3 or frames.shape[-1] != 3 or frames.shape[1] < 2 or not len(frames):
            raise ValueError("The recording must contain at least one frame of catheter points.")
        if not np.isfinite(frames).all():
            raise ValueError("The recording contains non-finite catheter positions.")
        target = demo.get("diagnostics/target_world_m")
        goal = None if target is None else target[-1].tolist()
        inlet = demo.get("diagnostics/navigation_inlet_world_m")
        inlet_world_m = None if inlet is None else inlet[-1]
        follower = read_follower(demo, len(frames))
        camera = demo.get("obs/fluoroscopy")
        fluoroscopy = None if camera is None else encode_fluoroscopy(camera, len(frames))
        if fluoroscopy is not None:
            for name, count in (("catheter_uv", frames.shape[1]), ("centerline_uv", len(centerline.points_mm))):
                projection = demo.get(f"diagnostics/fluoroscopy_{name}")
                if projection is not None:
                    fluoroscopy[name] = read_projection(projection, len(frames), count)

    # Use the same world transform for vessel coordinates and lumen radii.
    radius_scale = length_scale_from_affine(twin.world_from_patient_m) * 0.001
    if inlet_world_m is None:
        inlet_world_m = navigation_route_for_twin(twin).path_world_m[:2]
    inward = inlet_world_m[1] - inlet_world_m[0]
    data = {
        "vessels": twin.patient_mm_to_world(centerline.points_mm).round(6).tolist(),
        "edges": centerline.edges.tolist(),
        "radii": (centerline.radii_mm.reshape(-1) * radius_scale).round(6).tolist(),
        "frames": frames.astype(np.float64).round(6).tolist(),
        "goal": goal,
        "inlet": {"origin": inlet_world_m[0].tolist(), "inward": inward.tolist()},
        "fluoroscopy": fluoroscopy,
        "follower": follower,
        "fps": 30,  # Endoluminal navigation records one sample per 30 Hz control tick.
    }
    output.write_text(PAGE.replace("__PLAYBACK_DATA__", json.dumps(data, allow_nan=False)), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--patient-twin", type=Path, required=True, help="the manifest used to record the run")
    parser.add_argument("--output", type=Path, required=True, help="output HTML file")
    parser.add_argument("--episode", type=int, default=0, help="HDF5 demo index")
    args = parser.parse_args()
    try:
        export_playback(args.recording, args.patient_twin, args.output, args.episode)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(args.output)


if __name__ == "__main__":
    main()
