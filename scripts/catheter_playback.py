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
#fluoroscopy-image { width: 100%; aspect-ratio: 1; object-fit: contain; background: #080d11;
                     display: block; border-radius: 8px }
canvas { width: 100%; height: min(68vh, 620px); display: block; background: #172530;
         border-radius: 8px; touch-action: none; cursor: grab }
.controls { display: flex; align-items: center; gap: .75rem; margin-top: 1rem }
input { flex: 1; min-width: 3rem }
</style>
<h1>Catheter playback</h1>
<p>Blue vessels · White catheter · Red tip · Amber goal. Drag to rotate.</p>
<div class="views">
<canvas aria-label="Recorded catheter trajectory in the reference vessel geometry"></canvas>
<figure id="fluoroscopy" hidden>
<figcaption>Fluoroscopy</figcaption>
<img id="fluoroscopy-image" alt="Recorded fluoroscopy frame">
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
<script>
const { vessels, edges, radii, frames, goal, fps, fluoroscopy } = __PLAYBACK_DATA__;
const canvas = document.querySelector("canvas");
const ctx = canvas.getContext("2d");
const play = document.querySelector("#play");
const frame = document.querySelector("#frame");
const time = document.querySelector("#time");
const speed = document.querySelector("#speed");
frame.max = frames.length - 1;
const fluoroscopyImage = document.querySelector("#fluoroscopy-image");
if (fluoroscopy) {
  document.querySelector("#fluoroscopy").hidden = false;
  document.querySelector(".views").classList.add("with-fluoroscopy");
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

function draw() {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const dpr = devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  ctx.scale(dpr, dpr);
  const scale = 0.88 * Math.min(width, height) / extent;
  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch), sinP = Math.sin(pitch);
  function project(point) {
    const [x, y, z] = point.map((v, i) => v - center[i]);
    return [width / 2 + scale * (x * cosY - y * sinY),
            height / 2 - scale * (z * cosP + (x * sinY + y * cosY) * sinP)];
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
  ctx.beginPath();
  ctx.moveTo(...project(rod[0]));
  for (const point of rod.slice(1)) ctx.lineTo(...project(point));
  ctx.lineJoin = "round";
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#f2f7fa";
  ctx.stroke();
  dot(rod[rod.length - 1], "#ff6b6b", 4);
  if (fluoroscopy) {
    const imageIndex = fluoroscopy.frame_indices[index];
    if (imageIndex !== displayedFluoroscopy) {
      fluoroscopyImage.src = "data:image/jpeg;base64," + fluoroscopy.images[imageIndex];
      displayedFluoroscopy = imageIndex;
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
frame.oninput = () => { cursor = Number(frame.value); last = null; draw(); };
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


def encode_fluoroscopy(frames: h5py.Dataset, frame_count: int) -> dict:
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
    return {"images": images, "frame_indices": frame_indices}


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
        target = demo.get("diagnostics/target_world_m")
        goal = None if target is None else target[-1].tolist()
        camera = demo.get("obs/fluoroscopy")
        fluoroscopy = None if camera is None else encode_fluoroscopy(camera, len(frames))
    if frames.ndim != 3 or frames.shape[-1] != 3 or frames.shape[1] < 2 or not len(frames):
        raise ValueError("The recording must contain at least one frame of catheter points.")
    if not np.isfinite(frames).all():
        raise ValueError("The recording contains non-finite catheter positions.")

    # Use the same world transform for vessel coordinates and lumen radii.
    radius_scale = length_scale_from_affine(twin.world_from_patient_m) * 0.001
    data = {
        "vessels": twin.patient_mm_to_world(centerline.points_mm).round(6).tolist(),
        "edges": centerline.edges.tolist(),
        "radii": (centerline.radii_mm.reshape(-1) * radius_scale).round(6).tolist(),
        "frames": frames.astype(np.float64).round(6).tolist(),
        "goal": goal,
        "fluoroscopy": fluoroscopy,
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
