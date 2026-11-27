# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feed the catheter at a constant insertion velocity."""

import math
import os

import numpy as np

from i4h_common.world import apply_action
from i4h_engine.status import Status
from i4h_engine.task import Task, TickContext


class CatheterForward(Task):
    """Advance until arrival or the workflow's episode limit."""

    requires = {"action_space": "catheter_carm_velocity", "dof": 4}

    def __init__(self, *, name: str | None = None) -> None:
        super().__init__(name=name)
        option = "I4H_CATHETER_CARM_SWEEP_DEG_S"
        try:
            rate = float(os.environ.get(option, "0"))
        except ValueError as exc:
            raise ValueError(f"{option} must be a number between 0 and 30") from exc
        if not 0.0 <= rate <= 30.0:
            raise ValueError(f"{option} must be a number between 0 and 30")
        self._orbit_rate_radps = math.radians(rate)
        self._initial_angle_rad = None

    def on_enter(self, ctx: TickContext, inputs: object) -> None:
        if self._orbit_rate_radps:
            joints = ctx.scene.joints("robot")
            self._initial_angle_rad = joints.pos[:, joints.index_of("carm_orbit_rad")].astype(np.float64)

    def _orbit_command(self, ctx: TickContext) -> float | np.ndarray:
        if self._initial_angle_rad is None:
            return 0.0
        # Reflect the angle at AP and lateral. Using the angle difference over
        # one tick also handles a reversal between two control samples.
        limit = math.pi / 2.0
        start = np.clip(self._initial_angle_rad, 0.0, limit)
        travel = self._orbit_rate_radps * ctx.node_step * ctx.dt
        phase = (start + travel) % (2.0 * limit)
        next_phase = (phase + self._orbit_rate_radps * ctx.dt) % (2.0 * limit)
        angle = limit - np.abs(phase - limit)
        next_angle = limit - np.abs(next_phase - limit)
        return (next_angle - angle) / ctx.dt

    def tick(self, ctx: TickContext) -> Status:
        if np.all(ctx.scene.termination("success")):
            return Status.SUCCESS
        command = np.array([0.009, 0.0, 0.0, 0.0], dtype=np.float32)
        commands = np.tile(command, (ctx.num_envs, 1))
        commands[:, 3] = self._orbit_command(ctx)
        apply_action(ctx.act, commands)
        return Status.RUNNING
