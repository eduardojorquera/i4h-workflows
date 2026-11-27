# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from i4h_engine.status import Status
from i4h_tasks.basic.medical.catheter_forward import CatheterForward
from i4h_tasks.basic.medical.catheter_sweep import CatheterSweep


class _Actuation:
    def __init__(self) -> None:
        self.value = np.zeros((1, 4), dtype=np.float32)

    @property
    def action_space(self) -> str:
        return "catheter_carm_velocity"

    @property
    def dof(self) -> int:
        return 4

    def set_raw_action(self, action: np.ndarray, robot: str = "robot") -> None:
        del robot
        self.value = np.asarray(action, dtype=np.float32)

    def hold(self, robot: str = "robot") -> None:
        del robot


def test_sweep_emits_catheter_commands_and_carm_orbit() -> None:
    task = CatheterSweep(settle_s=0, hold_s=0, bend_s=0, advance_s=0.1, rotate_s=0.1, retract_s=0.1, orbit_s=0.1)
    act = _Actuation()
    ctx = SimpleNamespace(act=act, dt=0.1, num_envs=1)
    task.on_enter(ctx, object())

    assert task.tick(ctx) is Status.RUNNING
    np.testing.assert_allclose(act.value, [[0.012, 0.0, 0.0, 0.0]])
    assert task.tick(ctx) is Status.RUNNING
    np.testing.assert_allclose(act.value, [[0.0, 0.8, 0.0, 0.0]])
    assert task.tick(ctx) is Status.RUNNING
    np.testing.assert_allclose(act.value, [[-0.012, 0.0, 0.0, 0.0]])
    assert task.tick(ctx) is Status.RUNNING
    np.testing.assert_allclose(act.value, [[0.0, 0.0, 0.0, 0.45]])
    assert task.tick(ctx) is Status.RUNNING
    np.testing.assert_allclose(act.value, [[0.0, 0.0, 0.0, -0.45]])
    assert task.tick(ctx) is Status.SUCCESS
    np.testing.assert_allclose(act.value, [[0.0, 0.0, 0.0, 0.0]])


def test_default_sweep_holds_still_stops_and_steers_before_retraction():
    task = CatheterSweep()
    act = _Actuation()
    ctx = SimpleNamespace(act=act, dt=1 / 30, num_envs=1)
    task.on_enter(ctx, object())
    actions = []
    for _ in range(300):
        status = task.tick(ctx)
        actions.append(act.value[0].copy())
        if status is Status.SUCCESS:
            break
    assert status is Status.SUCCESS
    actions = np.asarray(actions)
    np.testing.assert_array_equal(actions[:30], 0)
    forward = np.flatnonzero(actions[:, 0] > 0)
    backward = np.flatnonzero(actions[:, 0] < 0)
    bend = np.flatnonzero(actions[:, 2] > 0)
    unbend = np.flatnonzero(actions[:, 2] < 0)
    assert forward[-1] < bend[0] < unbend[0] < backward[0]
    np.testing.assert_array_equal(actions[forward[-1] + 1 : forward[-1] + 11], 0)
    assert abs(float(actions[:, 2].sum()) * ctx.dt) < 0.02
    np.testing.assert_array_equal(actions[-1], 0)



def test_constant_forward_feed_until_arrival():
    controller = CatheterForward()
    arrived = np.array([False, False])
    act = _Actuation()
    ctx = SimpleNamespace(act=act, scene=SimpleNamespace(termination=lambda _: arrived), num_envs=2)

    for _ in range(3):
        assert controller.tick(ctx) is Status.RUNNING
        np.testing.assert_allclose(act.value, [[0.009, 0, 0, 0]] * 2)

    arrived[:] = True
    assert controller.tick(ctx) is Status.SUCCESS


def test_forward_feed_can_sweep_between_ap_and_lateral(monkeypatch):
    from i4h_common.types import JointState

    monkeypatch.setenv("I4H_CATHETER_CARM_SWEEP_DEG_S", "12")
    controller = CatheterForward()
    act = _Actuation()
    joints = JointState(pos=np.array([[np.pi / 4]]), vel=np.zeros((1, 1)), names=("carm_orbit_rad",))
    ctx = SimpleNamespace(
        act=act, scene=SimpleNamespace(termination=lambda _: np.array([False]), joints=lambda _: joints),
        num_envs=1, dt=1 / 30, node_step=0,
    )
    controller.on_enter(ctx, object())

    commands = []
    for step in range(600):
        ctx.node_step = step
        assert controller.tick(ctx) is Status.RUNNING
        commands.append(act.value[0].copy())

    commands = np.asarray(commands)
    np.testing.assert_allclose(commands[:, 0], 0.009)
    np.testing.assert_array_equal(commands[:, 1:3], 0)
    orbit_deg = 45 + np.degrees(np.cumsum(commands[:, 3], dtype=np.float64) * ctx.dt)
    assert orbit_deg.min() >= -1e-4
    assert orbit_deg.max() <= 90 + 1e-4
    assert orbit_deg.min() < 0.3
    assert orbit_deg.max() > 89.7
    assert commands[0, 3] > 0 and commands[150, 3] < 0 and commands[350, 3] > 0
