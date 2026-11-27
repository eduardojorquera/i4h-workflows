# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from i4h_common.navigation_route import FOLLOWER_MODES
from i4h_engine.status import Status
from i4h_engine.task import TickContext
from i4h_tasks.basic.medical.catheter_follow import CatheterFollow


def test_follow_keeps_steering_outside_goal_radius_at_end_of_projected_route(monkeypatch):
    pytest.importorskip("catheternav.control.controller")
    monkeypatch.setenv("I4H_CATHETER_CARM_SWEEP_DEG_S", "0")
    frames = np.array([
        [[0.100, 0.006, 0.0], [1, 0, 0], [0, -1, 0], [1, 0, 0]],
        [[0.100, 0.004, 0.0], [1, 0, 0], [0, -1, 0], [1, 0, 0]],
    ])
    observations = {
        "path": np.array([[0, 0, 0], [0.1, 0, 0]]),
        "radii": np.array([0.010, 0.010]),
        "junctions": np.empty((0, 3)),
        "arrival_tolerance": np.asarray(0.005),
        "tip_frame": frames,
    }
    arrived = np.zeros(2, dtype=bool)
    scene = SimpleNamespace(
        num_envs=2,
        observation=lambda group, name: observations[name],
        termination=lambda name: arrived,
    )
    actions = []
    ctx = TickContext(scene=scene, act=SimpleNamespace(set_raw_action=lambda value, _: actions.append(value)))
    task = CatheterFollow()
    task.on_enter(ctx, None)

    assert task.tick(ctx) is Status.RUNNING
    assert actions[-1][0, 2] > 0.0
    np.testing.assert_array_equal(actions[-1][1], 0.0)

    assert FOLLOWER_MODES[ctx.frame_diagnostics["follower_mode"]] == "steer"
    assert ctx.frame_diagnostics["follower_attempt"] == 0

    ctx.frame_diagnostics.clear()
    frames[0, 0, 1] = 0.004
    assert task.tick(ctx) is Status.RUNNING
    assert FOLLOWER_MODES[ctx.frame_diagnostics["follower_mode"]] == "hold"
    assert "follower_arc_m" not in ctx.frame_diagnostics

    arrived[:] = True
    assert task.tick(ctx) is Status.SUCCESS
