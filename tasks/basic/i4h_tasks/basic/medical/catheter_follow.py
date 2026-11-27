# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Follow a planned catheter route from simulated tip feedback."""

import logging

import numpy as np

from i4h_common.navigation_route import FOLLOWER_MODES
from i4h_common.world import apply_action
from i4h_engine.status import Status
from i4h_engine.task import TickContext
from i4h_tasks.basic.medical.catheter_forward import CatheterForward

_LOG = logging.getLogger(__name__)


class CatheterFollow(CatheterForward):
    """Use the hackathon controller while the scene owns arrival confirmation."""

    def on_enter(self, ctx: TickContext, inputs: object) -> None:
        from catheternav.control.controller import Controller, ControllerParams
        from catheternav.control.route_prep import branch_arcs_m

        super().on_enter(ctx, inputs)
        path = ctx.scene.observation("catheter_follow", "path")
        radii = ctx.scene.observation("catheter_follow", "radii")
        junctions = ctx.scene.observation("catheter_follow", "junctions")
        self._tolerance_m = float(ctx.scene.observation("catheter_follow", "arrival_tolerance"))
        # Disable the controller's projected-arc stop. Hold on the scene's
        # Euclidean threshold while it counts consecutive in-tolerance steps.
        params = ControllerParams(goal_stop_m=-1.0, branch_arcs_m=branch_arcs_m(path, junctions))
        self._controllers = [
            Controller(path, params, route_radii_m=radii if radii.size else None)
            for _ in range(ctx.num_envs)
        ]
        self._target = path[-1]

    def tick(self, ctx: TickContext) -> Status:
        from catheternav.control.controller import TipState

        arrived = ctx.scene.termination("success")
        if np.all(arrived):
            return Status.SUCCESS
        frames = ctx.scene.observation("catheter_follow", "tip_frame")
        commands = np.zeros((ctx.num_envs, 4), dtype=np.float32)
        commands[:, 3] = self._orbit_command(ctx)
        for i, (controller, frame) in enumerate(zip(self._controllers, frames, strict=True)):
            pos, tangent, bend, shaft = frame
            distance_m = float(np.linalg.norm(pos - self._target))
            if arrived[i] or distance_m <= self._tolerance_m:
                if i == 0:
                    ctx.frame_diagnostics.update(
                        follower_mode=FOLLOWER_MODES.index("hold"), follower_attempt=controller.attempt
                    )
                continue
            previous_mode = controller.mode
            action = controller.step(TipState(pos, tangent, ctx.elapsed(), bend, shaft), ctx.dt)
            commands[i, :3] = action[:3]
            if i == 0:
                ctx.frame_diagnostics.update(
                    follower_mode=FOLLOWER_MODES.index(controller.mode),
                    follower_arc_m=controller.arc_m,
                    follower_lateral_m=controller.lateral_m,
                    follower_attempt=controller.attempt,
                )
            if controller.mode != previous_mode or ctx.node_step % 60 == 0:
                _LOG.info(
                    "catheter env=%d mode=%s arc=%.1fmm lateral=%.1fmm target=%.1fmm attempts=%d",
                    i, controller.mode, controller.arc_m * 1000, controller.lateral_m * 1000,
                    distance_m * 1000, controller.attempt,
                )
            if controller.mode == "failed":
                return Status.FAILURE
        apply_action(ctx.act, commands)
        return Status.RUNNING
