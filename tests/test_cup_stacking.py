import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
SRC = Path(__file__).resolve().parents[1] / "packages/simulator/src/simulator"


def test_record_only_stacked_cups(monkeypatch):
    # The motion controller needs Isaac Lab, but the success check only needs cup positions.
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", Mock())
    monkeypatch.setitem(sys.modules, "leisaac.datagen.state_machine.base", SimpleNamespace(StateMachineBase=object))
    module = runpy.run_path(str(SRC / "datagen/state_machine/cup_stacking.py"))
    machine = module["CupStackingStateMachine"]()

    offsets = torch.tensor(
        [
            [0.01, 0.00, 0.09],
            [0.02, -0.02, 0.08],
            [-0.02, 0.02, 0.10],
            [0.021, 0.00, 0.09],
            [0.00, -0.021, 0.09],
            [0.00, 0.00, 0.00],
            [0.00, 0.00, 0.079],
            [0.00, 0.00, 0.101],
            [0.00, 0.00, -0.09],
        ]
    )
    pink = torch.zeros_like(offsets)
    pink[0] = torch.tensor([9.1, 6.48, 1.0])
    scene = {"pink_cup": Mock(), "blue_cup": Mock()}
    scene["pink_cup"].data.root_pos_w = pink
    scene["blue_cup"].data.root_pos_w = pink + offsets
    env = SimpleNamespace(scene=scene)

    assert machine.success_mask(env).tolist() == [True] * 3 + [False] * 6


def _load_cup_stacking_module(monkeypatch):
    math_stub = SimpleNamespace(
        axis_angle_from_quat=lambda q: torch.zeros((q.shape[0], 3), device=q.device, dtype=q.dtype),
        matrix_from_quat=lambda q: torch.eye(3, device=q.device, dtype=q.dtype)
        .unsqueeze(0)
        .expand(q.shape[0], -1, -1)
        .clone(),
        quat_apply=lambda q, v: v.clone(),
        quat_from_euler_xyz=lambda r, p, y: torch.stack(
            [torch.ones_like(r), torch.zeros_like(r), torch.zeros_like(r), torch.zeros_like(r)], dim=-1
        ),
        quat_inv=lambda q: q * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q.device, dtype=q.dtype),
        quat_mul=lambda q1, q2: q1.clone(),
    )
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", math_stub)
    monkeypatch.setitem(sys.modules, "leisaac.datagen.state_machine.base", SimpleNamespace(StateMachineBase=object))
    return runpy.run_path(str(SRC / "datagen/state_machine/cup_stacking.py"))


def _make_fake_env(num_envs: int = 1, blue_pos=None, pink_pos=None, ee_pos=None):
    device = torch.device("cpu")
    blue = torch.tensor([[0.5, 0.1, 0.05]], dtype=torch.float32).repeat(num_envs, 1)
    pink = torch.tensor([[0.5, -0.1, 0.05]], dtype=torch.float32).repeat(num_envs, 1)
    if blue_pos is not None:
        blue = blue_pos.clone()
    if pink_pos is not None:
        pink = pink_pos.clone()

    ee = torch.tensor([[0.3, 0.0, 0.4]], dtype=torch.float32).repeat(num_envs, 1)
    if ee_pos is not None:
        ee = ee_pos.clone()

    body_pos_w = ee.unsqueeze(1)
    body_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(num_envs, 1).unsqueeze(1)
    robot_data = SimpleNamespace(
        body_pos_w=body_pos_w,
        body_quat_w=body_quat_w,
        root_pos_w=torch.zeros((num_envs, 3), dtype=torch.float32),
        root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(num_envs, 1),
        joint_pos=torch.zeros((num_envs, 7), dtype=torch.float32),
    )
    jacobians = torch.zeros((num_envs, 1, 6, 7), dtype=torch.float32)
    robot = SimpleNamespace(
        data=robot_data,
        root_physx_view=SimpleNamespace(get_jacobians=lambda: jacobians),
    )
    scene = {
        "robot": robot,
        "blue_cup": SimpleNamespace(data=SimpleNamespace(root_pos_w=blue)),
        "pink_cup": SimpleNamespace(data=SimpleNamespace(root_pos_w=pink)),
    }
    return SimpleNamespace(scene=scene, device=device, num_envs=num_envs)


def _init_fake_machine(module, timing: str = "fixed"):
    machine = module["CupStackingStateMachine"](timing=timing)
    machine._ee_body_idx = 0
    machine._jacobi_body_idx = 0
    machine._arm_joint_ids = list(range(7))
    machine._jacobi_joint_ids = list(range(7))
    return machine


def _phase_target_pos(module, machine, env) -> torch.Tensor:
    blue = env.scene["blue_cup"].data.root_pos_w.clone()
    pink = env.scene["pink_cup"].data.root_pos_w.clone()
    if machine._event == 0:
        pos, _ = machine._phase_move_above_target(blue, env.num_envs, env.device)
        return pos
    if machine._event == 1:
        pos, _ = machine._phase_approach_blue(blue, env.num_envs, env.device)
        return pos
    if machine._event == 2:
        pos, _ = machine._phase_grasp_blue(blue, env.num_envs, env.device)
        return pos
    if machine._event == 3:
        pos, _ = machine._phase_lift_blue(blue, env.num_envs, env.device)
        return pos
    if machine._event == 4:
        pos, _ = machine._phase_move_above_pink(pink, env.num_envs, env.device)
        return pos
    if machine._event == 5:
        pos, _ = machine._phase_lower_to_release(pink, env.num_envs, env.device)
        return pos
    pos, _ = machine._phase_lift_away(pink, env.num_envs, env.device)
    return pos


def test_default_timing_is_fixed_and_rejects_unknown(monkeypatch):
    module = _load_cup_stacking_module(monkeypatch)
    machine = _init_fake_machine(module)

    assert machine.timing == "fixed"
    assert machine.MAX_STEPS == 960
    assert machine._events_dt == [160, 80, 20, 100, 120, 40, 80]

    with pytest.raises(ValueError, match="Unknown cup timing mode"):
        module["CupStackingStateMachine"](timing="unknown")

    env = _make_fake_env(num_envs=1)
    robot = env.scene["robot"]
    # Even if EE sits directly on every phase target from step 0, fixed mode takes all 600 steps.
    while not machine.is_episode_done:
        robot.data.body_pos_w[:, 0, :] = _phase_target_pos(module, machine, env)
        machine.get_action(env)
        machine.advance()

    assert machine.total_steps == 600
    assert machine.phase_steps == [160, 80, 20, 100, 120, 40, 80]
    assert machine.is_episode_done is True


def test_adaptive_phase0_skips_ramp_and_advances_early(monkeypatch):
    module = _load_cup_stacking_module(monkeypatch)
    fixed = _init_fake_machine(module, timing="fixed")
    adaptive = _init_fake_machine(module, timing="adaptive")

    blue = torch.tensor([[0.5, 0.1, 0.05]], dtype=torch.float32)
    initial_ee = torch.tensor([[0.2, -0.2, 0.4]], dtype=torch.float32)
    fixed._initial_ee_pos_w = initial_ee.clone()
    adaptive._initial_ee_pos_w = initial_ee.clone()

    fixed_pos, _ = fixed._phase_move_above_target(blue, 1, torch.device("cpu"))
    adaptive_pos, _ = adaptive._phase_move_above_target(blue, 1, torch.device("cpu"))
    expected_hover = blue.clone()
    expected_hover[:, 2] += module["_HOVER_Z_OFFSET"]

    assert torch.allclose(fixed_pos, initial_ee)
    assert torch.allclose(adaptive_pos, expected_hover)

    # Does not advance before _MIN_ADAPTIVE_STEPS even when stationary on target.
    env = _make_fake_env(num_envs=1, blue_pos=blue, ee_pos=expected_hover)
    for _ in range(module["_MIN_ADAPTIVE_STEPS"]):
        adaptive.get_action(env)
        assert adaptive._phase_arrived is False
        adaptive.advance()
        assert adaptive._event == 0

    # Does not advance when pos_err > 0.02 (stationary off target).
    off_target = expected_hover.clone()
    off_target[:, 0] += 0.025
    env.scene["robot"].data.body_pos_w[:, 0, :] = off_target
    adaptive.get_action(env)
    assert adaptive._phase_arrived is False
    adaptive.advance()
    assert adaptive._event == 0

    # Does not advance when step_move > 0.0005 even if pos_err == 0 on the second read.
    near_target = expected_hover.clone()
    near_target[:, 0] += 0.001
    env.scene["robot"].data.body_pos_w[:, 0, :] = near_target
    adaptive.get_action(env)
    adaptive.advance()
    env.scene["robot"].data.body_pos_w[:, 0, :] = expected_hover
    adaptive.get_action(env)
    assert adaptive._phase_arrived is False
    adaptive.advance()
    assert adaptive._event == 0

    # Multi-env: advances only when BOTH envs satisfy pos_err <= 0.02 and step_move <= 0.0005.
    adaptive_multi = _init_fake_machine(module, timing="adaptive")
    blue_multi = torch.tensor([[0.5, 0.1, 0.05], [0.5, -0.1, 0.05]], dtype=torch.float32)
    hover_multi = blue_multi.clone()
    hover_multi[:, 2] += module["_HOVER_Z_OFFSET"]
    far_env1 = hover_multi.clone()
    far_env1[1, 0] += 0.10

    env_multi = _make_fake_env(num_envs=2, blue_pos=blue_multi, ee_pos=far_env1)
    for _ in range(module["_MIN_ADAPTIVE_STEPS"]):
        adaptive_multi.get_action(env_multi)
        adaptive_multi.advance()
    assert adaptive_multi._event == 0

    # Env 0 is settled & stationary; env 1 moves onto target on this step (step_move > 0.0005).
    env_multi.scene["robot"].data.body_pos_w[:, 0, :] = hover_multi
    adaptive_multi.get_action(env_multi)
    assert adaptive_multi._phase_arrived is False
    adaptive_multi.advance()
    assert adaptive_multi._event == 0

    # Next step: both envs are on target and stationary -> arrives and transitions to Phase 1.
    adaptive_multi.get_action(env_multi)
    assert adaptive_multi._phase_arrived is True
    adaptive_multi.advance()
    assert adaptive_multi._event == 1
    assert adaptive_multi.step_count == 0
    assert adaptive_multi._prev_ee_pos_w is None
    assert adaptive_multi._phase_arrived is False


def test_adaptive_keeps_fixed_phases_and_respects_caps(monkeypatch):
    module = _load_cup_stacking_module(monkeypatch)
    machine = _init_fake_machine(module, timing="adaptive")
    env = _make_fake_env(num_envs=1)
    robot = env.scene["robot"]

    # Place EE on target immediately every step: Phases 0, 1, 4 finish at _MIN_ADAPTIVE_STEPS + 1,
    # while Phases 2, 3, 5, 6 always take their full fixed durations.
    phase_steps: list[int] = []
    current_phase = 0
    steps_in_phase = 0
    while not machine.is_episode_done:
        robot.data.body_pos_w[:, 0, :] = _phase_target_pos(module, machine, env)
        machine.get_action(env)
        machine.advance()
        steps_in_phase += 1
        if machine.is_episode_done or machine._event != current_phase:
            phase_steps.append(steps_in_phase)
            current_phase = machine._event
            steps_in_phase = 0

    min_early = module["_MIN_ADAPTIVE_STEPS"] + 1
    assert phase_steps == [min_early, min_early, 20, 100, min_early, 40, 80]
    assert machine.phase_steps == phase_steps
    assert machine.total_steps == sum(phase_steps)

    # Verify reset() clears per-episode adaptive state.
    machine.reset()
    assert machine.total_steps == 0
    assert machine.phase_steps == [0] * 7
    assert machine.step_count == 0
    assert machine._event == 0
    assert machine.is_episode_done is False
    assert machine._prev_ee_pos_w is None
    assert machine._phase_arrived is False

    # When EE never arrives, adaptive phases hit their exact caps (total 940 steps).
    robot.data.body_pos_w[:, 0, :] = torch.tensor([[10.0, 10.0, 10.0]], dtype=torch.float32)
    cap_steps: list[int] = []
    current_phase = 0
    steps_in_phase = 0
    while not machine.is_episode_done:
        machine.get_action(env)
        machine.advance()
        steps_in_phase += 1
        if machine.is_episode_done or machine._event != current_phase:
            cap_steps.append(steps_in_phase)
            current_phase = machine._event
            steps_in_phase = 0

    assert cap_steps == [280, 120, 20, 100, 300, 40, 80]
    assert machine.phase_steps == cap_steps
    assert machine.total_steps == 940
    assert machine.is_episode_done is True


def test_fallen_mask_checks_cup_height_relative_to_env_origin(monkeypatch):
    module = _load_cup_stacking_module(monkeypatch)
    machine = _init_fake_machine(module)
    assert not hasattr(machine, "task_object_names")

    origins = torch.tensor([[1.0, 2.0, 5.0], [3.0, 4.0, 10.0]], dtype=torch.float32)

    class _Scene(dict):
        pass

    def make_env(blue_rel_z, pink_rel_z):
        blue = origins.clone()
        pink = origins.clone()
        blue[:, 2] += torch.tensor(blue_rel_z, dtype=torch.float32)
        pink[:, 2] += torch.tensor(pink_rel_z, dtype=torch.float32)
        env = _make_fake_env(num_envs=2, blue_pos=blue, pink_pos=pink)
        env.scene = _Scene(env.scene)
        env.scene.env_origins = origins
        return env

    # Countertop (0.875), tipped cup trace (0.897), and exact threshold (0.80) are not fallen.
    assert machine.fallen_mask(make_env([0.897, 0.875], [0.875, 0.80])).tolist() == [False, False]
    # Floor height (0.0) or just below 0.80 on blue_cup trips only that env.
    assert machine.fallen_mask(make_env([0.0, 0.897], [0.875, 0.875])).tolist() == [True, False]
    # Floor height on pink_cup trips only that env.
    assert machine.fallen_mask(make_env([0.875, 0.875], [0.897, 0.0])).tolist() == [False, True]
    assert machine.fallen_mask(make_env([0.799, 0.0], [0.875, 0.0])).tolist() == [True, True]
