# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feed the catheter at a constant insertion velocity."""

import numpy as np

from i4h_common.world import apply_action
from i4h_engine.status import Status
from i4h_engine.task import Task, TickContext


class CatheterForward(Task):
    """Advance until arrival or the workflow's episode limit."""

    requires = {"action_space": "catheter_carm_velocity", "dof": 4}

    def tick(self, ctx: TickContext) -> Status:
        if np.all(ctx.scene.termination("success")):
            return Status.SUCCESS
        command = np.array([0.009, 0.0, 0.0, 0.0], dtype=np.float32)
        apply_action(ctx.act, np.tile(command, (ctx.num_envs, 1)))
        return Status.RUNNING
