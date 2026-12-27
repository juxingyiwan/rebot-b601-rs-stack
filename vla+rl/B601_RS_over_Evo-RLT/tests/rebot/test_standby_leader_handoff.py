"""Offline checks for leader standby in policy mode and SPACE auto-alignment."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import dual_control as mod
from evo_rlt.adapters.lerobot.rebot.home_geometry import (
    end_effector_min_z_m,
    leader_table_safe_target,
)
from tests.rebot.test_control import MemorySession


def _clocked(monkeypatch):
    clock = [10.0]

    def _sleep(dt):
        clock[0] += dt

    timing = NS(monotonic=lambda: clock[0], sleep=_sleep)
    monkeypatch.setattr(mod, "time", timing)
    monkeypatch.setattr("tests.rebot.test_control.time", timing)
    return clock


def test_table_safe_target_lifts_deep_grasp_poses_and_preserves_high_poses():
    home = np.zeros(7)
    assert end_effector_min_z_m(home) > 0.15
    np.testing.assert_array_equal(leader_table_safe_target(home, min_z_m=0.055), home)

    mid_air = np.array([20.0, 60.0, 50.0, -30.0, 0.0, 0.0, 100.0])
    assert end_effector_min_z_m(mid_air) > 0.055
    np.testing.assert_array_equal(leader_table_safe_target(mid_air, min_z_m=0.055), mid_air)

    deep_poses = [
        np.array([26.94, 112.81, 71.06, -41.82, 5.63, 31.11, 88.4]),
        np.array([35.40, 128.65, 94.22, -58.93, -6.64, 76.01, 66.8]),
        np.array([38.48, 125.89, 89.91, -52.63, 0.29, 43.90, 95.5]),
    ]
    for q in deep_poses:
        assert end_effector_min_z_m(q) < 0.0
        safe = leader_table_safe_target(q, min_z_m=0.055)
        assert end_effector_min_z_m(safe) >= 0.055 - 1e-4
        assert safe[1] < q[1] - 10.0
        for j in (0, 2, 3, 4, 5, 6):
            assert safe[j] == pytest.approx(q[j])


def test_policy_standby_keeps_leader_at_zero_and_retreats_smoothly(monkeypatch):
    clock = _clocked(monkeypatch)
    pair = MemorySession()
    pair.poses["leader"] = np.array([20.0, 80.0, 60.0, -40.0, 0.0, 30.0, 120.0])
    events = []
    ctl = mod.DualRebotControl(
        pair,
        alignment_tolerance_deg=[5.0] * 7,
        event=lambda kind, **kw: events.append(dict(event=kind, **kw)),
        policy_sync_leader=False,
    )

    follower_goal = np.array([30.0, 90.0, 70.0, -45.0, 2.0, 40.0, 180.0])
    clock[0] += 0.25  # Simulate 250ms chunk inference pause -> dt clamped to 0.05s
    ctl.send_policy_action(mod.physical_to_action(follower_goal))
    np.testing.assert_allclose(pair.commands[-1]["follower"]["physical"], follower_goal)
    step = pair.commands[-1]["leader"]["physical"]
    assert np.max(np.abs(np.array(step[:6]) - np.array([20.0, 80.0, 60.0, -40.0, 0.0, 30.0]))) <= (
        mod.LEADER_STANDBY_ARM_SPEED_DEG_S * 0.05 + 1e-6
    )

    for _ in range(150):
        clock[0] += 0.033
        ctl.send_policy_action(mod.physical_to_action(follower_goal))

    np.testing.assert_allclose(pair.poses["leader"], np.zeros(7), atol=1e-6)
    np.testing.assert_allclose(pair.poses["follower"], follower_goal, atol=1e-6)
    assert events[-1]["event"] == "policy_applied"


def test_space_auto_aligns_leader_with_table_guard_and_zero_jump_handoff(monkeypatch):
    clock = _clocked(monkeypatch)
    pair = MemorySession()
    events = []
    ctl = mod.DualRebotControl(
        pair,
        alignment_tolerance_deg=[5.0] * 7,
        event=lambda kind, **kw: events.append(dict(event=kind, **kw)),
        policy_sync_leader=False,
    )

    deep_grasp = np.array([38.48, 125.89, 89.91, -52.63, 0.29, 43.90, 95.45])
    clock[0] += 0.05
    ctl.send_policy_action(mod.physical_to_action(deep_grasp))
    np.testing.assert_allclose(pair.poses["leader"], np.zeros(7))

    pre_align_cmd_count = len(pair.commands)
    ctl.set_manual_control(True)

    assert not pair.stopped
    assert ctl.mode == "manual"
    align_started = [e for e in events if e["event"] == "leader_align_started"]
    align_done = [e for e in events if e["event"] == "leader_align_completed"]
    assert len(align_started) == 1 and len(align_done) == 1

    # Throughout alignment, follower stayed frozen at deep_grasp and leader stayed table-safe.
    for cmd in pair.commands[pre_align_cmd_count:]:
        np.testing.assert_allclose(cmd["follower"]["physical"], deep_grasp)
        assert end_effector_min_z_m(cmd["leader"]["physical"]) >= 0.055 - 1e-4

    leader_sl = float(pair.poses["leader"][1])
    assert 105.0 <= leader_sl <= 113.0

    # Stationary hand -> zero jump on follower.
    action_now = mod.action_to_physical(ctl.get_action())
    np.testing.assert_allclose(action_now, deep_grasp, atol=1e-8)

    # Pushing leader down +3 deg pushes follower down +3 deg to ~128.89 while leader < 116 deg.
    pair.poses["leader"][1] += 3.0
    pushed_f = mod.action_to_physical(ctl.send_manual_action(ctl.get_action()))
    assert pushed_f[1] == pytest.approx(deep_grasp[1] + 3.0)
    assert pair.poses["leader"][1] < 116.0

    # Releasing SPACE captures leader at its current measured pose (zero jump).
    released_leader_pose = pair.poses["leader"].copy()
    ctl.set_manual_control(False)
    assert ctl.mode == "position"
    release_cmd = [
        cmd for cmd in pair.commands if cmd["leader"]["mode"] == "position"
    ][-1]
    np.testing.assert_allclose(release_cmd["leader"]["physical"], released_leader_pose, atol=1e-8)

    # Subsequent policy steps glide leader back to [0]*7 standby smoothly.
    for _ in range(200):
        clock[0] += 0.033
        ctl.send_policy_action(mod.physical_to_action(deep_grasp))
    np.testing.assert_allclose(pair.poses["leader"], np.zeros(7), atol=1e-6)


def test_start_with_teleop_at_home_skips_alignment_loop(monkeypatch):
    _clocked(monkeypatch)
    pair = MemorySession()
    events = []
    ctl = mod.DualRebotControl(
        pair,
        alignment_tolerance_deg=[5.0] * 7,
        event=lambda kind, **kw: events.append(dict(event=kind, **kw)),
        policy_sync_leader=False,
    )
    ctl.set_manual_control(True)
    assert ctl.mode == "manual"
    assert not any(e["event"] == "leader_align_started" for e in events)



def test_owner_pair_and_pair_controller_wiring_for_standby_mode(monkeypatch, tmp_path):
    from evo_rlt.adapters.lerobot.rebot import controller as ctrl_mod
    from tests.rebot import test_control as fixtures
    from tests.rebot.test_policy_tracking import OwnerPair

    clock = [20.0]
    timing = NS(monotonic=lambda: clock[0], sleep=lambda dt: clock.__setitem__(0, clock[0] + dt))
    monkeypatch.setattr(mod, "time", timing)
    monkeypatch.setattr(fixtures, "time", timing)

    pair = OwnerPair()
    leader_robot, leader_state = fixtures.plant()
    pair.states["leader"] = leader_state
    pair.runtimes["leader"] = fixtures.SimulatedManualRuntime(
        leader_robot,
        "leader",
        manual_profile=fixtures.profile(),
        gravity=lambda _: np.ones(6) * 0.1,
    )
    pair.runtimes["leader"]._send_manual = lambda measured: None

    ctl = mod.DualRebotControl(pair, alignment_tolerance_deg=[5.0] * 7, policy_sync_leader=False)
    grasp = np.array([35.0, 120.0, 88.0, -50.0, 0.0, 40.0, 100.0])
    clock[0] += 0.05
    ctl.send_policy_action(mod.physical_to_action(grasp))
    np.testing.assert_allclose(pair.runtimes["follower"].target, grasp)
    np.testing.assert_allclose(pair.runtimes["leader"].target, np.zeros(7))

    ctl.set_manual_control(True)
    assert not pair.stopped and ctl.mode == "manual"
    assert end_effector_min_z_m(pair.states["leader"]["physical"]) >= 0.055 - 1e-4
    ctl.send_manual_action(ctl.get_action())
    ctl.set_manual_control(False)
    assert not pair.stopped and ctl.mode == "position"

    class StubSession:
        ready = True
        closed = False
        cancelled = False
        errors = []

        def __init__(self, owners, output_dir):
            pass

        def open(self):
            pass

        def request_stop(self):
            pass

        def close(self):
            self.closed = True

        def runtime_exchange(self, op, payloads=None):
            return pair.runtime_exchange(op, payloads)

    body = ctrl_mod.PairController(
        (),
        {},
        tmp_path / "pair_out",
        manual_enabled=True,
        session_factory=StubSession,
        policy_sync_leader=False,
    )
    body.prepare()
    body.connect()
    assert body.control.policy_sync_leader is False
    body.close()
