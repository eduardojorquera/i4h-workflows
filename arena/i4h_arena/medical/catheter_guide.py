# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Straight proximal support for the part of a catheter outside the lumen."""

import warp as wp
from catheter_vasculature_solver import CathRodSolver


@wp.kernel
def _project_external_guide(
    predicted: wp.array(dtype=wp.vec3),
    inverse_mass: wp.array(dtype=float),
    inlet: wp.vec3,
    inward: wp.vec3,
    points_per_env: int,
    segment_length: float,
):
    index = wp.tid()
    local = index % points_per_env
    if local == 0 or inverse_mass[index] <= 0.0:
        return
    # Limit support to the proximal material that can still be outside. A
    # distal branch can cross the inlet plane without entering the guide.
    root_remaining = wp.dot(inlet - predicted[index - local], inward)
    if root_remaining <= 0.0 or float(local) * segment_length > root_remaining + segment_length:
        return
    offset = wp.dot(predicted[index] - inlet, inward)
    if offset < 0.0:
        predicted[index] = inlet + offset * inward


class GuidedCathRodSolver(CathRodSolver):
    """Constrain lateral motion behind the inlet while allowing axial slide."""

    def __init__(self, *args, guide_inlet, **kwargs):
        super().__init__(*args, **kwargs)
        self._guide_inlet = wp.vec3(*guide_inlet)
        self._guide_direction = wp.vec3(*kwargs["track_dir"])
        self._guide_segment_length = float(kwargs["segment_length"])

    def _project_guide(self, workspace, count: int, points_per_env: int, device: str) -> None:
        wp.launch(
            _project_external_guide,
            dim=count,
            inputs=[
                workspace.predicted_positions,
                workspace.inv_masses,
                self._guide_inlet,
                self._guide_direction,
                points_per_env,
                self._guide_segment_length,
            ],
            device=device,
        )

    def _pre_constraints_hook(self, ws, dt: float, dev: str) -> None:
        super()._pre_constraints_hook(ws, dt, dev)
        self._project_guide(ws, ws.num_points, ws.num_points, dev)

    def _pre_constraints_hook_batched(self, bws, dt: float, dev: str) -> None:
        super()._pre_constraints_hook_batched(bws, dt, dev)
        self._project_guide(bws, bws.np_total, bws.num_points_per_rod, dev)
