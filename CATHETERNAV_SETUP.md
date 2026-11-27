# CatheterNav patient-twin teleoperation

## Local changes

- [Fluoroscopy configuration](arena/i4h_arena/assets/fluoroscopy_catheter_navigation.py) renders at 512 × 512 pixels to reduce per-frame ray count by 75%. The physical detector size stays at 0.6144 m square. Faster simulation steps can make held teleop keys move the catheter farther per real second.
- [Catheter initialization](arena/i4h_arena/embodiments/catheter.py) reads `I4H_CATHETER_INSERTION_ALLOWANCE_MM` when loading a patient twin. The value is the route distance to leave ahead of the tip at reset. It must be positive and finite. The default is 120 mm. Shaft initialization seeds at least 10% of the route, and the free distal guidance window is 1.5 times the requested allowance.
- The shared data is under `patients_data/`. Use `patient_twins/s0011_aorta_bif_connected/patient_twin.yaml` and keep its sibling `s0011_aorta_bif` directory alongside it. The connected manifest references the sibling's CT volume, vessel mask, and anatomy USD. The separate `patients_data/s0011` directory holds the source CT and segmentation masks.
- The connected centerline has 515 points, 514 edges, one junction, and three endpoints. The workflow builds a route of about 636 mm. An allowance of 462 mm seeds the tip about 174 mm from the default access point, roughly 20 mm before the iliac bifurcation along the route.

The existing changes to `arena/uv.lock`, `tasks/gr00t_n15/uv.lock`, and `tasks/gr00t_n17/uv.lock` were already present before this work.

## Run in the 3D viewport without fluoroscopy

From the `i4h-workflows` root, run:

```bash
./run.sh endoluminal_navigation --teleop --no-cameras \
  --patient-twin patients_data/patient_twins/s0011_aorta_bif_connected/patient_twin.yaml
```

Focus the Isaac Sim viewport. Use **W/S** to insert or retract, **A/D** to
rotate, **Z/C** to bend the tip, and **R** to reset. The amber sphere marks
the navigation goal. The translucent vessel mesh shows the reference anatomy
while the live catheter interacts with the deformable lumen. The viewport
uses the twin's `anatomy_usd` and the physics uses its centerline and lumen radii.

For a scripted motion check, replace `--teleop` with `--mode demo`. This
exercises the controls for a short sweep. Use teleoperation to navigate to
the goal. The 3D view skips the fluoroscopy renderer and its CUDA Toolkit
probe. Isaac Sim and Newton still need their normal GPU runtime.

## Run with CUDA fluoroscopy

On this machine, Slang needed the CUDA 12.8 runtime compiler and headers already bundled with Isaac Sim. `CUDA_PATH` exposes the Toolkit layout for device initialization. `LD_LIBRARY_PATH` exposes NVRTC to Slang when it compiles the first fluoroscopy shader. The launcher below locates the installed files and creates fresh temporary symlinks for each run.

Run from the `i4h-workflows` root:

```bash
I4H_CATHETER_INSERTION_ALLOWANCE_MM=462 \
  ./scripts/run_with_bundled_cuda.sh endoluminal_navigation --teleop --fluoro-device cuda \
  --patient-twin patients_data/patient_twins/s0011_aorta_bif_connected/patient_twin.yaml
```

For Vulkan teleop, run:

```bash
I4H_CATHETER_INSERTION_ALLOWANCE_MM=462 \
  ./run.sh endoluminal_navigation --teleop --fluoro-device vulkan \
  --patient-twin patients_data/patient_twins/s0011_aorta_bif_connected/patient_twin.yaml
```

## Verification

- Both manifests loaded through the local patient-twin loader and both produced a navigation route.
- Workflow lint and CPU checks of the default, custom, and invalid insertion allowance values passed.
- The operator confirmed CUDA teleop worked with both environment variables on the RTX 4090 Laptop GPU with NVIDIA driver 580.178.04.
