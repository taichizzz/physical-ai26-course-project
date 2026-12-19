import ast
import contextlib
import importlib
import json
import runpy
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/simulator/src"))
from simulator.datagen import cup_positions  # noqa: E402


@pytest.fixture
def env_cfg(monkeypatch):
    reset = SimpleNamespace(reset_objects_apart=object())
    monkeypatch.setitem(sys.modules, "simulator.utils.domain_randomization", reset)
    ranges = {
        "blue_cup": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0)},
        "pink_cup": {"x": (0.02, 0.05), "y": (0.02, 0.05), "z": (0.0, 0.0)},
    }
    scene = SimpleNamespace(
        blue_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(8.95, 6.52, 1.0))),
        pink_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(9.07, 6.43, 1.0))),
    )
    events = SimpleNamespace(
        light=SimpleNamespace(func=str, params={"intensity_range": (4500, 5500)}),
        cups=SimpleNamespace(func=reset.reset_objects_apart, params={"pose_ranges": ranges, "min_distance": 0.11}),
    )
    return SimpleNamespace(scene=scene, events=events)


def test_default_preserves_the_original_starts(env_cfg):
    scene = deepcopy(env_cfg.scene)
    params = deepcopy(env_cfg.events.cups.params)
    cup_positions.configure(env_cfg, "default")
    assert env_cfg.scene == scene
    assert env_cfg.events.cups.params == params


def test_wide_only_changes_cup_positions(env_cfg):
    light = deepcopy(env_cfg.events.light)
    cup_positions.configure(env_cfg, "wide")
    assert env_cfg.scene.blue_cup.init_state.pos == (8.90, 6.48, 1.0)
    assert env_cfg.scene.pink_cup.init_state.pos == (9.10, 6.48, 1.0)
    params = env_cfg.events.cups.params
    for name in ("blue_cup", "pink_cup"):
        assert params["pose_ranges"][name] == {"x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (0.0, 0.0)}
    assert params["min_distance"] == 0.11
    assert env_cfg.events.light == light


def test_configure_rejects_unknown_mode_and_ambiguous_resets(env_cfg):
    with pytest.raises(ValueError, match="Unknown cup_positions mode"):
        cup_positions.configure(env_cfg, "unknown")

    env_cfg.events.second = env_cfg.events.cups
    with pytest.raises(ValueError, match="Expected one cup reset event, found 2"):
        cup_positions.configure(env_cfg, "wide")

    del env_cfg.events.second
    del env_cfg.events.cups
    with pytest.raises(ValueError, match="Expected one cup reset event, found 0"):
        cup_positions.configure(env_cfg, "wide")


def test_resume_requires_matching_positions(env_cfg, tmp_path):
    path = tmp_path / "cup_positions.json"
    default = cup_positions.configure(env_cfg, "default")
    wide = cup_positions.configure(env_cfg, "wide")
    with pytest.raises(ValueError, match="Cannot verify"):
        cup_positions.check_resume(path, default)

    path.write_text(json.dumps(wide))
    cup_positions.check_resume(path, wide)
    with pytest.raises(ValueError, match="--cup_positions wide"):
        cup_positions.check_resume(path, default)
    with pytest.raises(ValueError, match="positions differ"):
        cup_positions.check_resume(path, dict(wide, min_distance=0.15))


def test_settings_path_leaves_dataset_creation_to_recorder(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "lerobot.utils.constants", SimpleNamespace(HF_LEROBOT_HOME=tmp_path))
    args = SimpleNamespace(use_lerobot_recorder=True, lerobot_dataset_repo_id="team/cups")
    assert cup_positions.settings_path(args) == tmp_path / "team/cups/meta/cup_positions.json"
    assert not (tmp_path / "team/cups").exists()

    with pytest.raises(ValueError, match="--lerobot_dataset_repo_id"):
        cup_positions.settings_path(SimpleNamespace(use_lerobot_recorder=True, lerobot_dataset_repo_id=None))

    args = SimpleNamespace(use_lerobot_recorder=False, dataset_file=tmp_path / "cups.hdf5")
    assert cup_positions.settings_path(args) == tmp_path / "cups.hdf5.cup_positions.json"
    alt_args = SimpleNamespace(use_lerobot_recorder=False, dataset_file=tmp_path / "cups.h5")
    assert cup_positions.settings_path(alt_args) == tmp_path / "cups.h5.cup_positions.json"


def test_wide_rejected_before_starting_other_tasks(monkeypatch, capsys):
    launcher = Mock()
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=launcher))
    monkeypatch.setattr("multiprocessing.get_start_method", lambda: "spawn")
    args = ["generate.py", "--task", "HCIS-CutleryArrangement-SingleArm-v0", "--cup_positions", "wide"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))
    assert exc.value.code == 2
    assert "requires --task HCIS-CupStacking-SingleArm-v0" in capsys.readouterr().err
    launcher.assert_not_called()


def _parse_cup_presets(path: Path) -> tuple[dict, dict]:
    tree = ast.parse(path.read_text())
    positions = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AnnAssign)
            and getattr(node.target, "id", "") in ("blue_cup", "pink_cup")
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", "") == "RigidObjectCfg"
        ):
            state = next(kw.value for kw in node.value.keywords if kw.arg == "init_state")
            positions[node.target.id] = ast.literal_eval(next(kw.value for kw in state.keywords if kw.arg == "pos"))
    event = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "randomize_objects_apart"
    )
    return positions, {kw.arg: ast.literal_eval(kw.value) for kw in event.keywords}


def test_real_sampler_matches_default_and_public_eval(monkeypatch):
    torch = pytest.importorskip("torch")

    math_stub = SimpleNamespace(
        sample_uniform=lambda low, high, dims, device: low + (high - low) * torch.rand(dims, device=device),
        quat_from_euler_xyz=lambda x, y, z: torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=x.device).repeat(len(x), 1),
        quat_mul=lambda q, r: q,
    )
    monkeypatch.setitem(sys.modules, "isaaclab", SimpleNamespace(utils=SimpleNamespace(math=math_stub)))
    monkeypatch.setitem(sys.modules, "isaaclab.utils", SimpleNamespace(math=math_stub))
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", math_stub)
    monkeypatch.setitem(sys.modules, "isaaclab.utils.assets", SimpleNamespace(NVIDIA_NUCLEUS_DIR=""))
    monkeypatch.setitem(
        sys.modules,
        "isaaclab.managers",
        SimpleNamespace(
            EventTermCfg=SimpleNamespace,
            ManagerTermBase=object,
            SceneEntityCfg=lambda name="light": SimpleNamespace(name=name),
        ),
    )

    import simulator.utils as sim_utils

    had_attr = hasattr(sim_utils, "domain_randomization")
    old_attr = getattr(sim_utils, "domain_randomization", None)
    old_mod = sys.modules.pop("simulator.utils.domain_randomization", None)
    try:
        dr = importlib.import_module("simulator.utils.domain_randomization")

        defaults = _parse_cup_presets(ROOT / "packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py")
        public = _parse_cup_presets(ROOT / "eval/cup_stacking_eval.py")

        def make_cfg():
            pos, kwargs = deepcopy(defaults)
            scene = SimpleNamespace(**{k: SimpleNamespace(init_state=SimpleNamespace(pos=p)) for k, p in pos.items()})
            events = SimpleNamespace(
                domain_randomize_1=SimpleNamespace(func=object(), params={"intensity_range": (4500, 5500)}),
                domain_randomize_0=dr.randomize_objects_apart(**kwargs),
                default_reset=None,
            )
            return SimpleNamespace(scene=scene, events=events)

        def actual(cfg):
            return (
                {k: getattr(cfg.scene, k).init_state.pos for k in defaults[0]},
                {k: v for k, v in cfg.events.domain_randomize_0.params.items() if k != "max_retries"},
            )

        class Scene(dict):
            pass

        n = 1024

        class Asset:
            def __init__(self, pos):
                self.data = SimpleNamespace(
                    default_root_state=torch.tensor([*pos, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).repeat(n, 1)
                )

            def write_root_pose_to_sim(self, poses, env_ids):
                self.xy = poses[:, :2]

            def write_root_velocity_to_sim(self, vel, env_ids):
                pass

        def sample_resets(cfg):
            scene = Scene({name: Asset(pos) for name, pos in actual(cfg)[0].items()})
            scene.env_origins = torch.zeros(n, 3)
            env = SimpleNamespace(scene=scene, device="cpu", num_envs=n)
            event = cfg.events.domain_randomize_0
            torch.manual_seed(1122)
            event.func(env, torch.arange(n), **event.params)
            return torch.stack([scene["blue_cup"].xy, scene["pink_cup"].xy], dim=1)

        ref = sample_resets(make_cfg())
        for mode, expected in (("default", defaults), ("wide", public)):
            cfg = make_cfg()
            cup_positions.configure(cfg, mode)
            assert actual(cfg) == expected
            loc = sample_resets(cfg)
            if mode == "default":
                assert torch.equal(loc, ref)
            assert cfg.events.domain_randomize_1.params == {"intensity_range": (4500, 5500)}
            for idx, name in enumerate(("blue_cup", "pink_cup")):
                axes = expected[1]["pose_ranges"][name]
                for axis_idx, axis in enumerate(("x", "y")):
                    low, high = [expected[0][name][axis_idx] + delta for delta in axes[axis]]
                    values = loc[:, idx, axis_idx]
                    assert values.min() >= low - 1e-5 and values.max() <= high + 1e-5
                    assert values.min() < low + 0.005 and values.max() > high - 0.005
            min_dist = torch.linalg.vector_norm(loc[:, 0] - loc[:, 1], dim=1).min().item()
            assert min_dist >= 0.11 - 1e-5

        cfg_near = make_cfg()
        cup_positions.configure(cfg_near, "near12")
        loc_near = sample_resets(cfg_near)
        assert loc_near[:, 0, 0].min() >= 8.78 - 1e-5 and loc_near[:, 0, 0].max() <= 9.02 + 1e-5
        assert loc_near[:, 0, 1].min() >= 6.36 - 1e-5 and loc_near[:, 0, 1].max() <= 6.45 + 1e-5
        assert loc_near[:, 0, 1].min() < 6.365 and loc_near[:, 0, 1].max() > 6.445
        assert loc_near[:, 1, 0].min() >= 8.98 - 1e-5 and loc_near[:, 1, 0].max() <= 9.22 + 1e-5
        assert loc_near[:, 1, 1].min() >= 6.36 - 1e-5 and loc_near[:, 1, 1].max() <= 6.60 + 1e-5
        assert torch.linalg.vector_norm(loc_near[:, 0] - loc_near[:, 1], dim=1).min().item() >= 0.11 - 1e-5
    finally:
        if old_mod is not None:
            sys.modules["simulator.utils.domain_randomization"] = old_mod
        else:
            sys.modules.pop("simulator.utils.domain_randomization", None)
        if had_attr:
            sim_utils.domain_randomization = old_attr
        elif hasattr(sim_utils, "domain_randomization"):
            delattr(sim_utils, "domain_randomization")


def _install_generate_stubs(
    monkeypatch,
    tmp_path,
    *,
    initial_episodes: int,
    resume: bool,
    outcomes=None,
    sm_steps: int = 42,
    with_scene: bool = False,
    num_envs: int = 1,
    steps_per_round: int = 0,
    fall_on_step: int | None = None,
    task_object_names: tuple[str, ...] = (),
    sm_phase_steps: list[int] | None = None,
    drop_sm_total_steps: bool = False,
    sm_cls=None,
    app_close_side_effect=None,
    finalize_side_effect=None,
    on_env_created=None,
):
    reset_fn = object()
    light_fn = object()
    monkeypatch.setitem(
        sys.modules,
        "simulator.utils.domain_randomization",
        SimpleNamespace(reset_objects_apart=reset_fn, randomize_light=light_fn),
    )
    monkeypatch.setitem(sys.modules, "lerobot.utils.constants", SimpleNamespace(HF_LEROBOT_HOME=tmp_path))

    if "torch" not in sys.modules:
        class _FakeTensor:
            def __init__(self, values):
                self._values = values

            def to(self, **kwargs):
                return self

            def clone(self):
                return self

            def bool(self):
                return self

            def tolist(self):
                return list(self._values)

        torch_stub = SimpleNamespace(
            Tensor=_FakeTensor,
            bool="bool",
            zeros=lambda shape, **kwargs: _FakeTensor([False] * shape[0]),
            full=lambda shape, val, **kwargs: _FakeTensor([bool(val)] * shape[0]),
            inference_mode=contextlib.nullcontext,
        )
        monkeypatch.setitem(sys.modules, "torch", torch_stub)
    else:
        torch_stub = sys.modules["torch"]

    class _AppLauncher:
        add_app_launcher_args = staticmethod(lambda parser: parser.add_argument("--device", default="cpu"))

        def __init__(self, args):
            self.app = SimpleNamespace(
                is_running=lambda: True,
                is_exiting=lambda: False,
                close=Mock(side_effect=app_close_side_effect),
            )
            seen["app"] = self.app

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=_AppLauncher))
    monkeypatch.setitem(sys.modules, "isaaclab.envs", SimpleNamespace(DirectRLEnv=object, ManagerBasedRLEnv=object))
    monkeypatch.setitem(
        sys.modules,
        "isaaclab.managers",
        SimpleNamespace(
            DatasetExportMode=SimpleNamespace(EXPORT_SUCCEEDED_ONLY="new", EXPORT_ALL="all"),
            TerminationTermCfg=SimpleNamespace,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "leisaac.enhance.managers",
        SimpleNamespace(
            EnhanceDatasetExportMode=SimpleNamespace(
                EXPORT_SUCCEEDED_ONLY_RESUME="resume", EXPORT_ALL_RESUME="all_resume"
            ),
            StreamingRecorderManager=Mock(),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "leisaac.enhance.datasets.lerobot_dataset_handler",
        SimpleNamespace(LeRobotDatasetCfg=SimpleNamespace),
    )
    monkeypatch.setitem(sys.modules, "simulator.tasks", SimpleNamespace())

    seen = {}
    outcomes_iter = iter(outcomes) if outcomes is not None else None

    class _FakeStateMachine:
        def __init__(self, timing="fixed"):
            seen["sm_timing"] = timing
            self.task_object_names = task_object_names
            self._step = 0
            self._round_steps_target = steps_per_round
            self._episode_done = steps_per_round == 0
            if not drop_sm_total_steps:
                self.total_steps = sm_steps
            if sm_phase_steps is not None:
                self.phase_steps = list(sm_phase_steps)

        @property
        def is_episode_done(self) -> bool:
            return self._episode_done

        def setup(self, env):
            pass

        def reset(self):
            self._step = 0
            self._episode_done = self._round_steps_target == 0

        def pre_step(self, env):
            pass

        def get_action(self, env):
            return None

        def advance(self):
            self._step += 1
            if self._step >= self._round_steps_target:
                self._episode_done = True

        def success_mask(self, env):
            env_outcomes = [next(outcomes_iter, True) if outcomes_iter is not None else True for _ in range(env.num_envs)]
            if with_scene and hasattr(env, "scene") and fall_on_step is None:
                blue_rows = [
                    [10.07 + idx, 8.43, 1.08] if ok else [10.0 + idx, 8.4, 0.9]
                    for idx, ok in enumerate(env_outcomes)
                ]
                env.scene.rigid_objects["blue_cup"].data.root_pos_w = torch_stub.tensor(blue_rows)
            if hasattr(torch_stub, "tensor"):
                return torch_stub.tensor(env_outcomes)
            return torch_stub.full((env.num_envs,), env_outcomes[0])

    cup_sm_cls = sm_cls if sm_cls is not None else _FakeStateMachine
    monkeypatch.setitem(
        sys.modules,
        "simulator.datagen.state_machine.cup_stacking",
        SimpleNamespace(CupStackingStateMachine=cup_sm_cls),
    )
    monkeypatch.setitem(
        sys.modules,
        "simulator.datagen.state_machine.cutlery_arrangement",
        SimpleNamespace(CutleryArrangementStateMachine=_FakeStateMachine),
    )
    monkeypatch.setitem(
        sys.modules,
        "simulator.datagen.state_machine.toy_blocks_collection",
        SimpleNamespace(ToyBlocksCollectionStateMachine=_FakeStateMachine),
    )

    def make_env_cfg(task_name, device=None, num_envs=1):
        ranges = {
            "blue_cup": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0)},
            "pink_cup": {"x": (0.02, 0.05), "y": (0.02, 0.05), "z": (0.0, 0.0)},
        }
        return SimpleNamespace(
            scene=SimpleNamespace(
                blue_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(8.95, 6.52, 1.0))),
                pink_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(9.07, 6.43, 1.0))),
            ),
            events=SimpleNamespace(
                cups=SimpleNamespace(func=reset_fn, params={"pose_ranges": ranges, "min_distance": 0.11}),
                rect_light=SimpleNamespace(
                    func=light_fn,
                    params={
                        "asset_cfg": SimpleNamespace(name="rect_light"),
                        "intensity_range": (4500.0, 5500.0),
                        "color_temperature_range": (5300.0, 5900.0),
                    },
                ),
            ),
            tracked_object_names=["blue_cup", "pink_cup"],
            recorded_light_names=["rect_light"],
            terminations=SimpleNamespace(time_out=object(), success=object()),
            recorders=SimpleNamespace(),
            use_teleop_device=Mock(),
        )

    monkeypatch.setitem(sys.modules, "isaaclab_tasks.utils", SimpleNamespace(parse_env_cfg=make_env_cfg))

    class _FakeRecorder:
        def __init__(self, rec_cfg, dataset_cfg, env):
            repo_dir = tmp_path / dataset_cfg.repo_id
            if not resume:
                assert not repo_dir.exists()
            (repo_dir / "meta").mkdir(parents=True, exist_ok=True)
            self.exported_successful_episode_count = 0
            self._dataset_file_handler = SimpleNamespace(get_num_episodes=lambda: initial_episodes)
            self.finalize = Mock(side_effect=finalize_side_effect)
            seen["recorder_calls"] = seen.get("recorder_calls", 0) + 1
            seen["recorder"] = self

    recorder_cls = Mock(side_effect=_FakeRecorder)
    monkeypatch.setitem(sys.modules, "simulator.utils.lerobot_recorder", SimpleNamespace(LeRobotRecorderManager=recorder_cls))

    def fake_gym_make(task_name, cfg):
        seen["env_cfg"] = cfg
        step_counter = {"n": 0}
        env = SimpleNamespace(
            num_envs=num_envs,
            device="cpu",
            sim=SimpleNamespace(render=Mock()),
            recorder_manager=SimpleNamespace(),
            termination_manager=SimpleNamespace(active_terms=["success"], set_term_cfg=Mock(), compute=Mock()),
            step=Mock(),
            reset=Mock(),
            close=Mock(),
        )
        if with_scene:
            class _FakeScene(dict):
                pass

            def make_positions():
                blue = torch_stub.tensor([[9.95 + i, 8.52, 1.0] for i in range(num_envs)])
                pink = torch_stub.tensor([[10.07 + i, 8.43, 1.0] for i in range(num_envs)])
                return blue, pink

            blue_t, pink_t = make_positions()
            objs = {
                "blue_cup": SimpleNamespace(data=SimpleNamespace(root_pos_w=blue_t)),
                "pink_cup": SimpleNamespace(data=SimpleNamespace(root_pos_w=pink_t)),
            }
            scene = _FakeScene(objs)
            scene.env_origins = torch_stub.tensor([[1.0 + i, 2.0, 0.0] for i in range(num_envs)])
            scene.rigid_objects = objs
            env.scene = scene

            def reset_scene():
                b, p = make_positions()
                scene.rigid_objects["blue_cup"].data.root_pos_w = b
                scene.rigid_objects["pink_cup"].data.root_pos_w = p
                step_counter["n"] = 0

            def step_scene(actions):
                step_counter["n"] += 1
                if fall_on_step is not None and step_counter["n"] == fall_on_step:
                    scene.rigid_objects["blue_cup"].data.root_pos_w[0, 2] = -0.1

            env.reset = Mock(side_effect=reset_scene)
            env.step = Mock(side_effect=step_scene)
        seen["env"] = env
        if on_env_created is not None:
            on_env_created(env)
        return SimpleNamespace(unwrapped=env)

    gym_make = Mock(side_effect=fake_gym_make)
    monkeypatch.setitem(sys.modules, "gymnasium", SimpleNamespace(make=gym_make))
    monkeypatch.setattr("multiprocessing.get_start_method", lambda: "spawn")
    return seen, gym_make, recorder_cls


def test_generate_writes_checks_and_blocks_cup_positions(monkeypatch, tmp_path):
    base_args = [
        "generate.py",
        "--task",
        "HCIS-CupStacking-SingleArm-v0",
        "--record",
        "--use_lerobot_recorder",
        "--lerobot_dataset_repo_id",
        "team/cups-wide",
        "--dataset_file",
        str(tmp_path / "unused.hdf5"),
    ]

    # (a) Fresh wide recording creates meta/cup_positions.json only after LeRobot opens the dataset.
    seen, gym_make, recorder_cls = _install_generate_stubs(monkeypatch, tmp_path, initial_episodes=0, resume=False)
    monkeypatch.setattr(sys, "argv", [*base_args, "--cup_positions", "wide", "--num_demos", "1"])
    mod = runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))
    mod["main"]()

    assert gym_make.call_count == 1
    assert recorder_cls.call_count == 1
    assert seen["env_cfg"].scene.blue_cup.init_state.pos == (8.90, 6.48, 1.0)
    assert seen["env_cfg"].scene.pink_cup.init_state.pos == (9.10, 6.48, 1.0)
    settings_file = tmp_path / "team/cups-wide/meta/cup_positions.json"
    saved = json.loads(settings_file.read_text())
    assert saved["mode"] == "wide"
    assert saved["blue_cup"]["offsets"] == {"x": [-0.1, 0.1], "y": [-0.1, 0.1], "z": [0.0, 0.0]}

    # (b) Matching --resume passes check_resume and preserves meta/cup_positions.json.
    raw_before = settings_file.read_text()
    seen_resume, gym_make_resume, recorder_resume = _install_generate_stubs(
        monkeypatch, tmp_path, initial_episodes=1, resume=True
    )
    monkeypatch.setattr(sys, "argv", [*base_args, "--cup_positions", "wide", "--resume", "--num_demos", "2"])
    mod_resume = runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))
    mod_resume["main"]()

    assert gym_make_resume.call_count == 1
    assert recorder_resume.call_count == 1
    assert settings_file.read_text() == raw_before

    # (c) Mismatched --resume fails before gym.make or recorder creation and leaves metadata intact.
    _, gym_make_bad, recorder_bad = _install_generate_stubs(monkeypatch, tmp_path, initial_episodes=1, resume=True)
    monkeypatch.setattr(sys, "argv", [*base_args, "--resume", "--num_demos", "2"])
    mod_bad = runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))
    with pytest.raises(ValueError, match="--cup_positions wide"):
        mod_bad["main"]()

    gym_make_bad.assert_not_called()
    recorder_bad.assert_not_called()
    assert settings_file.read_text() == raw_before


def test_wide12_and_wide_lighting_configure(monkeypatch):
    reset_fn = object()
    light_fn = object()
    monkeypatch.setitem(
        sys.modules,
        "simulator.utils.domain_randomization",
        SimpleNamespace(reset_objects_apart=reset_fn, randomize_light=light_fn),
    )

    def make_cfg():
        ranges = {
            "blue_cup": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0)},
            "pink_cup": {"x": (0.02, 0.05), "y": (0.02, 0.05), "z": (0.0, 0.0)},
        }
        return SimpleNamespace(
            scene=SimpleNamespace(
                blue_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(8.95, 6.52, 1.0))),
                pink_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(9.07, 6.43, 1.0))),
            ),
            events=SimpleNamespace(
                cups=SimpleNamespace(func=reset_fn, params={"pose_ranges": ranges, "min_distance": 0.11}),
                rect_light=SimpleNamespace(
                    func=light_fn,
                    params={
                        "asset_cfg": SimpleNamespace(name="rect_light"),
                        "intensity_range": (4500.0, 5500.0),
                        "color_temperature_range": (5300.0, 5900.0),
                    },
                ),
            ),
        )

    cfg = make_cfg()
    settings = cup_positions.configure(cfg, "wide12", lighting="wide", timing="adaptive")
    assert cfg.scene.blue_cup.init_state.pos == (8.90, 6.48, 1.0)
    assert cfg.scene.pink_cup.init_state.pos == (9.10, 6.48, 1.0)
    for name in ("blue_cup", "pink_cup"):
        assert cfg.events.cups.params["pose_ranges"][name] == {"x": (-0.12, 0.12), "y": (-0.12, 0.12), "z": (0.0, 0.0)}
    assert cfg.events.rect_light.params["intensity_range"] == (2000.0, 9000.0)
    assert cfg.events.rect_light.params["color_temperature_range"] == (2800.0, 7000.0)
    assert settings["mode"] == "wide12"
    assert settings["lighting"] == {
        "mode": "wide",
        "intensity_range": [2000.0, 9000.0],
        "color_temperature_range": [2800.0, 7000.0],
    }
    assert settings["timing"] == "adaptive"

    # Default lighting leaves rect_light untouched and omits lighting/timing keys for fixed timing.
    cfg_default = make_cfg()
    cfg_default.events.rect_light.func = str
    default_settings = cup_positions.configure(cfg_default, "default", lighting="default", timing="fixed")
    assert cfg_default.events.rect_light.params["intensity_range"] == (4500.0, 5500.0)
    assert "lighting" not in default_settings
    assert "timing" not in default_settings

    # Missing or duplicate rect_light events fail when lighting="wide".
    cfg_missing = make_cfg()
    del cfg_missing.events.rect_light
    with pytest.raises(ValueError, match="Expected one rect_light reset event, found 0"):
        cup_positions.configure(cfg_missing, "wide12", lighting="wide")

    cfg_dup = make_cfg()
    cfg_dup.events.rect_light_2 = cfg_dup.events.rect_light
    with pytest.raises(ValueError, match="Expected one rect_light reset event, found 2"):
        cup_positions.configure(cfg_dup, "wide12", lighting="wide")

    with pytest.raises(ValueError, match="Unknown cup_lighting mode"):
        cup_positions.configure(make_cfg(), "default", lighting="bright")
    with pytest.raises(ValueError, match="Unknown cup_timing mode"):
        cup_positions.configure(make_cfg(), "default", timing="fast")


def test_resume_checks_wide12_lighting_and_timing(monkeypatch, tmp_path):
    reset_fn = object()
    light_fn = object()
    monkeypatch.setitem(
        sys.modules,
        "simulator.utils.domain_randomization",
        SimpleNamespace(reset_objects_apart=reset_fn, randomize_light=light_fn),
    )

    def make_cfg():
        ranges = {
            "blue_cup": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0)},
            "pink_cup": {"x": (0.02, 0.05), "y": (0.02, 0.05), "z": (0.0, 0.0)},
        }
        return SimpleNamespace(
            scene=SimpleNamespace(
                blue_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(8.95, 6.52, 1.0))),
                pink_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(9.07, 6.43, 1.0))),
            ),
            events=SimpleNamespace(
                cups=SimpleNamespace(func=reset_fn, params={"pose_ranges": ranges, "min_distance": 0.11}),
                rect_light=SimpleNamespace(
                    func=light_fn,
                    params={
                        "asset_cfg": SimpleNamespace(name="rect_light"),
                        "intensity_range": (4500.0, 5500.0),
                        "color_temperature_range": (5300.0, 5900.0),
                    },
                ),
            ),
        )

    path = tmp_path / "cup_positions.json"
    legacy_wide = cup_positions.configure(make_cfg(), "wide")
    assert "lighting" not in legacy_wide and "timing" not in legacy_wide
    path.write_text(json.dumps(legacy_wide))

    # Legacy JSON without lighting/timing resumes cleanly with default lighting and fixed timing.
    cup_positions.check_resume(path, cup_positions.configure(make_cfg(), "wide", lighting="default", timing="fixed"))

    with pytest.raises(ValueError, match="--cup_positions wide"):
        cup_positions.check_resume(path, cup_positions.configure(make_cfg(), "wide12"))
    with pytest.raises(ValueError, match="--cup_lighting default"):
        cup_positions.check_resume(path, cup_positions.configure(make_cfg(), "wide", lighting="wide"))
    with pytest.raises(ValueError, match="--cup_timing fixed"):
        cup_positions.check_resume(path, cup_positions.configure(make_cfg(), "wide", timing="adaptive"))

    wide12_full = cup_positions.configure(make_cfg(), "wide12", lighting="wide", timing="adaptive")
    path.write_text(json.dumps(wide12_full))
    cup_positions.check_resume(path, wide12_full)
    with pytest.raises(ValueError, match="--cup_positions wide12"):
        cup_positions.check_resume(path, cup_positions.configure(make_cfg(), "wide", lighting="wide", timing="adaptive"))
    with pytest.raises(ValueError, match="--cup_lighting wide"):
        cup_positions.check_resume(path, cup_positions.configure(make_cfg(), "wide12", lighting="default", timing="adaptive"))
    with pytest.raises(ValueError, match="--cup_timing adaptive"):
        cup_positions.check_resume(path, cup_positions.configure(make_cfg(), "wide12", lighting="wide", timing="fixed"))


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--cup_positions", "wide12"),
        ("--cup_positions", "near12"),
        ("--cup_lighting", "wide"),
        ("--cup_timing", "adaptive"),
    ],
)
def test_cup_flags_rejected_for_other_tasks(monkeypatch, capsys, flag, value):
    launcher = Mock()
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=launcher))
    monkeypatch.setattr("multiprocessing.get_start_method", lambda: "spawn")
    args = ["generate.py", "--task", "HCIS-CutleryArrangement-SingleArm-v0", flag, value]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))
    assert exc.value.code == 2
    assert "requires --task HCIS-CupStacking-SingleArm-v0" in capsys.readouterr().err
    launcher.assert_not_called()


def test_generate_forwards_timing_and_writes_attempt_log(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    monkeypatch.setattr("simulator.utils.scene_factors.light_values", lambda scene, name, ids: [[6200.0, 4100.0] for _ in ids])

    # (a) --attempt_log without --record forwards timing, applies wide12/wide lighting, and logs start/final factors.
    attempt_log = tmp_path / "logs" / "standalone.jsonl"
    seen_standalone, _, _ = _install_generate_stubs(
        monkeypatch,
        tmp_path,
        initial_episodes=0,
        resume=False,
        outcomes=[True],
        sm_steps=315,
        sm_phase_steps=[100, 35, 20, 100, 80, 40, 80],
        with_scene=True,
    )
    standalone_args = [
        "generate.py",
        "--task",
        "HCIS-CupStacking-SingleArm-v0",
        "--cup_positions",
        "wide12",
        "--cup_lighting",
        "wide",
        "--cup_timing",
        "adaptive",
        "--seed",
        "7",
        "--num_demos",
        "1",
        "--attempt_log",
        str(attempt_log),
    ]
    monkeypatch.setattr(sys, "argv", standalone_args)
    mod = runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))
    mod["main"]()

    assert seen_standalone["sm_timing"] == "adaptive"
    assert seen_standalone["env_cfg"].events.cups.params["pose_ranges"]["blue_cup"]["x"] == (-0.12, 0.12)
    assert seen_standalone["env_cfg"].events.rect_light.params["intensity_range"] == (2000.0, 9000.0)
    assert seen_standalone["env_cfg"].events.rect_light.params["color_temperature_range"] == (2800.0, 7000.0)

    records = [json.loads(line) for line in attempt_log.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["type"] == "header"
    assert records[0]["version"] == 1
    assert records[0]["session"] == 1
    assert records[0]["seed"] == 7
    assert records[0]["record"] is False
    assert records[0]["cup_positions"] == "wide12"
    assert records[0]["cup_lighting"] == "wide"
    assert records[0]["cup_timing"] == "adaptive"
    assert records[1]["type"] == "attempt"
    assert records[1]["session"] == 1
    assert records[1]["attempt"] == 1
    assert records[1]["status"] == "succeeded"
    assert records[1]["steps"] == 315
    assert records[1]["phase_steps"] == [100, 35, 20, 100, 80, 40, 80]
    assert records[1]["aborted_fall"] is False
    assert records[1]["factors"]["lighting"] == {"rect_light": [6200.0, 4100.0]}
    assert records[1]["factors"]["object_position"]["blue_cup"] == pytest.approx([8.95, 6.52, 1.0])
    assert records[1]["final_object_position"]["blue_cup"] == pytest.approx([9.07, 6.43, 1.08])

    # Reusing the same --attempt_log without --resume must fail before gym.make and keep the file intact.
    raw_standalone = attempt_log.read_text()
    _, gym_make_overwrite, _ = _install_generate_stubs(
        monkeypatch, tmp_path, initial_episodes=0, resume=False, outcomes=[True], with_scene=True
    )
    monkeypatch.setattr(sys, "argv", standalone_args)
    with pytest.raises(FileExistsError, match="Attempt log already exists"):
        runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))["main"]()
    gym_make_overwrite.assert_not_called()
    assert attempt_log.read_text() == raw_standalone

    # (b) --record + --use_lerobot_recorder writes default meta/attempts.jsonl, and --resume writes a session 2 header and continues attempt numbering.
    base_args = [
        "generate.py",
        "--task",
        "HCIS-CupStacking-SingleArm-v0",
        "--cup_positions",
        "wide12",
        "--cup_lighting",
        "wide",
        "--cup_timing",
        "adaptive",
        "--record",
        "--use_lerobot_recorder",
        "--lerobot_dataset_repo_id",
        "team/cups-wide12",
        "--dataset_file",
        str(tmp_path / "unused.hdf5"),
    ]
    seen_rec, _, _ = _install_generate_stubs(
        monkeypatch, tmp_path, initial_episodes=0, resume=False, outcomes=[True, False], sm_steps=280, with_scene=True
    )
    monkeypatch.setattr(sys, "argv", [*base_args, "--seed", "11", "--num_demos", "2"])
    runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))["main"]()

    assert seen_rec["sm_timing"] == "adaptive"
    default_log = tmp_path / "team/cups-wide12/meta/attempts.jsonl"
    rec_lines = [json.loads(line) for line in default_log.read_text().splitlines()]
    assert [r["type"] for r in rec_lines] == ["header", "attempt", "attempt"]
    assert rec_lines[0]["session"] == 1
    assert rec_lines[0]["seed"] == 11
    assert [r["status"] for r in rec_lines[1:]] == ["succeeded", "failed"]
    assert [r["attempt"] for r in rec_lines[1:]] == [1, 2]
    assert [r["session"] for r in rec_lines[1:]] == [1, 1]
    assert rec_lines[1]["final_object_position"]["blue_cup"] == pytest.approx([9.07, 6.43, 1.08])
    assert rec_lines[2]["final_object_position"]["blue_cup"] == pytest.approx([9.0, 6.4, 0.9])

    _install_generate_stubs(
        monkeypatch, tmp_path, initial_episodes=1, resume=True, outcomes=[True], sm_steps=250, with_scene=True
    )
    monkeypatch.setattr(sys, "argv", [*base_args, "--seed", "12", "--resume", "--num_demos", "2"])
    runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))["main"]()

    resumed_lines = [json.loads(line) for line in default_log.read_text().splitlines()]
    assert [r["type"] for r in resumed_lines] == ["header", "attempt", "attempt", "header", "attempt"]
    assert resumed_lines[3]["session"] == 2
    assert resumed_lines[3]["seed"] == 12
    assert resumed_lines[4]["session"] == 2
    assert resumed_lines[4]["attempt"] == 3
    assert resumed_lines[4]["status"] == "succeeded"
    assert resumed_lines[4]["steps"] == 250


def test_generate_num_envs_fall_and_round_step_counting(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    monkeypatch.setattr("simulator.utils.scene_factors.light_values", lambda scene, name, ids: [[5000.0, 5600.0] for _ in ids])

    attempt_log = tmp_path / "logs" / "multi.jsonl"
    _install_generate_stubs(
        monkeypatch,
        tmp_path,
        initial_episodes=0,
        resume=False,
        outcomes=[False, True],
        with_scene=True,
        num_envs=2,
        steps_per_round=4,
        fall_on_step=2,
        task_object_names=("blue_cup",),
        drop_sm_total_steps=True,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py",
            "--task",
            "HCIS-CutleryArrangement-SingleArm-v0",
            "--num_envs",
            "2",
            "--seed",
            "99",
            "--num_demos",
            "2",
            "--attempt_log",
            str(attempt_log),
        ],
    )
    runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))["main"]()

    records = [json.loads(line) for line in attempt_log.read_text().splitlines()]
    assert [r["type"] for r in records] == ["header", "attempt", "attempt"]
    assert [r["env_id"] for r in records[1:]] == [0, 1]
    assert [r["attempt"] for r in records[1:]] == [1, 2]
    assert [r["status"] for r in records[1:]] == ["failed", "succeeded"]
    assert all(r["aborted_fall"] is True for r in records[1:])
    assert all(r["steps"] == 2 for r in records[1:])
    assert "phase_steps" not in records[1]
    assert records[1]["factors"]["object_position"]["blue_cup"] == pytest.approx([8.95, 6.52, 1.0])
    assert records[2]["factors"]["object_position"]["blue_cup"] == pytest.approx([8.95, 6.52, 1.0])
    assert records[1]["final_object_position"]["blue_cup"] == pytest.approx([8.95, 6.52, -0.1])
    assert records[2]["final_object_position"]["blue_cup"] == pytest.approx([8.95, 6.52, 1.0])


def test_attempt_log_path_hdf5_and_writer_guards(tmp_path):
    hdf5_args = SimpleNamespace(
        attempt_log=None,
        record=True,
        task="HCIS-CupStacking-SingleArm-v0",
        use_lerobot_recorder=False,
        dataset_file=tmp_path / "cups.hdf5",
    )
    assert cup_positions.attempt_log_path(hdf5_args) == tmp_path / "cups.hdf5.attempts.jsonl"

    other_args = SimpleNamespace(
        attempt_log=None,
        record=True,
        task="HCIS-CutleryArrangement-SingleArm-v0",
        use_lerobot_recorder=False,
        dataset_file=tmp_path / "cutlery.hdf5",
    )
    assert cup_positions.attempt_log_path(other_args) is None

    log_path = tmp_path / "guard.jsonl"
    writer = cup_positions.AttemptLogWriter(log_path, {"seed": 1}, append=False)
    writer.write_attempt(1, 0, "failed", 600, False, None, None)
    writer.close()

    with pytest.raises(FileExistsError, match="Attempt log already exists"):
        cup_positions.AttemptLogWriter(log_path, {"seed": 2}, append=False)

    resumed = cup_positions.AttemptLogWriter(log_path, {"seed": 2}, append=True)
    assert resumed.session == 2
    assert resumed.next_attempt == 2
    resumed.write_attempt(resumed.next_attempt, 0, "succeeded", 420, False, None, None)
    resumed.close()
    assert [json.loads(line)["type"] for line in log_path.read_text().splitlines()] == [
        "header",
        "attempt",
        "header",
        "attempt",
    ]


def _cup_record_args(tmp_path, *, num_envs=1, num_demos=1):
    return [
        "generate.py",
        "--task", "HCIS-CupStacking-SingleArm-v0",
        "--num_envs", str(num_envs),
        "--num_demos", str(num_demos),
        "--record", "--use_lerobot_recorder",
        "--lerobot_dataset_repo_id", "team/test-cups",
        "--dataset_file", str(tmp_path / "unused.hdf5"),
        "--attempt_log", str(tmp_path / "attempts.jsonl"),
    ]


@pytest.mark.parametrize("fault", ["reset", "step", "score", "export", "write", "write_close", "finalize", "stopped", "exiting"])
def test_collection_errors_reach_the_cli(monkeypatch, tmp_path, capsys, fault):
    def setup_env(env):
        if fault == "reset":
            env.reset.side_effect = RuntimeError("reset error")
        elif fault == "step":
            env.step.side_effect = RuntimeError("step error")
        elif fault == "export":
            # The first reset starts the episode. The next exports it.
            env.reset.side_effect = [None, RuntimeError("export error")]
        elif fault == "stopped":
            seen["app"].is_running = Mock(side_effect=[True, False])
        elif fault == "exiting":
            seen["app"].is_exiting = Mock(side_effect=[False, True])

    seen, _, _ = _install_generate_stubs(
        monkeypatch, tmp_path, initial_episodes=0, resume=False, steps_per_round=1,
        on_env_created=setup_env, app_close_side_effect=SystemExit(0),
        finalize_side_effect=RuntimeError("finalize error") if fault in ("finalize", "write_close") else None,
    )
    if fault == "score":
        sm = sys.modules["simulator.datagen.state_machine.cup_stacking"].CupStackingStateMachine
        monkeypatch.setattr(sm, "success_mask", Mock(side_effect=RuntimeError("score error")))

    closed = Mock()

    class Log(cup_positions.AttemptLogWriter):
        def write_attempt(self, **kwargs):
            if fault in ("write", "write_close"):
                raise OSError("write error")
            super().write_attempt(**kwargs)

        def close(self):
            super().close()
            closed()
            if fault == "write_close":
                raise OSError("close error")

    monkeypatch.setattr(cup_positions, "AttemptLogWriter", Log)
    monkeypatch.setattr(sys, "argv", _cup_record_args(tmp_path))
    monkeypatch.setattr("os._exit", sys.exit)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "scripts/datagen/generate.py"), run_name="__main__")

    assert exc.value.code == 1
    seen["recorder"].finalize.assert_called_once()
    seen["app"].close.assert_not_called()
    if fault != "reset":
        closed.assert_called_once()
    stderr = capsys.readouterr().err
    if fault in ("stopped", "exiting"):
        assert "Simulator stopped" in stderr
    elif fault == "write_close":
        assert all(msg in stderr for msg in ("write error", "finalize error", "close error"))
    else:
        assert f"{fault} error" in stderr
    if fault == "score":
        assert len((tmp_path / "attempts.jsonl").read_text().splitlines()) == 1  # header only


@pytest.mark.parametrize("interrupt", [False, True])
def test_unsuccessful_stack_and_ctrl_c_close_cleanly(monkeypatch, tmp_path, interrupt):
    import signal

    def setup_env(env):
        if interrupt:
            env.step.side_effect = lambda actions: signal.raise_signal(signal.SIGINT)

    seen, _, _ = _install_generate_stubs(
        monkeypatch, tmp_path, initial_episodes=0, resume=False, outcomes=[False],
        steps_per_round=1, on_env_created=setup_env,
    )
    monkeypatch.setattr(sys, "argv", _cup_record_args(tmp_path))
    runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))["main"]()

    seen["recorder"].finalize.assert_called_once()
    seen["env"].close.assert_called_once()
    seen["app"].close.assert_called_once()
    attempts = (tmp_path / "attempts.jsonl").read_text().splitlines()[1:]
    assert [json.loads(row)["status"] for row in attempts] == ([] if interrupt else ["failed"])


def test_cup_falls_are_tracked_per_environment_and_reset_each_round(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr("simulator.utils.scene_factors.light_values", lambda scene, name, ids: [[5000.0, 5600.0] for _ in ids])
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", Mock())
    monkeypatch.setitem(sys.modules, "leisaac.datagen.state_machine.base", SimpleNamespace(StateMachineBase=object))
    module = runpy.run_path(str(ROOT / "packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py"))

    class ShortCupStacking(module["CupStackingStateMachine"]):
        def setup(self, env):
            self._events_dt = [4]

        def get_action(self, env):
            return None

    def setup_env(env):
        origins = env.scene.env_origins
        origins[:, 2] = torch.tensor([5.0, 10.0])
        blue = env.scene["blue_cup"].data.root_pos_w
        pink = env.scene["pink_cup"].data.root_pos_w

        def reset():
            pink[:] = origins + torch.tensor([0.0, 0.0, 0.964])
            blue[:] = origins + torch.tensor([0.0, 0.1, 0.966])
            env.step.reset_mock()

        def step(actions):
            current_round = env.reset.call_count
            step_num = env.step.call_count
            if current_round == 1 and step_num == 2:
                blue[0, 2] = origins[0, 2] + 0.09
                blue[1, 2] = origins[1, 2] + 0.897
            elif current_round == 3:
                if step_num == 1:
                    blue[0, 2] = origins[0, 2] + 0.09
                elif step_num == 3:
                    pink[1, 2] = origins[1, 2] + 0.09
            elif step_num == 4:
                # Both finish with good offsets. A previous fall still counts.
                blue[:] = pink + torch.tensor([0.0, 0.0, 0.09])

        env.reset.side_effect = reset
        env.step.side_effect = step

    seen, _, _ = _install_generate_stubs(
        monkeypatch, tmp_path, initial_episodes=0, resume=False, with_scene=True,
        num_envs=2, sm_cls=ShortCupStacking, on_env_created=setup_env,
    )
    monkeypatch.setattr(sys, "argv", _cup_record_args(tmp_path, num_envs=2, num_demos=6))
    runpy.run_path(str(ROOT / "scripts/datagen/generate.py"))["main"]()

    rows = (tmp_path / "attempts.jsonl").read_text().splitlines()[1:]
    attempts = [json.loads(line) for line in rows]
    assert [(a["env_id"], a["status"], a["aborted_fall"], a["steps"]) for a in attempts] == [
        (0, "failed", True, 4), (1, "succeeded", False, 4),
        (0, "succeeded", False, 4), (1, "succeeded", False, 4),
        (0, "failed", True, 3), (1, "failed", True, 3),
    ]
    env = seen["env"]
    calls = env.termination_manager.set_term_cfg.call_args_list
    masks = [call.args[1].func(env).tolist() for call in calls]
    assert [mask for mask in masks if any(mask)] == [[False, True], [True, True]]


def test_near12_configure_resume_and_sampler(monkeypatch, tmp_path):
    reset_fn = object()
    light_fn = object()
    monkeypatch.setitem(
        sys.modules,
        "simulator.utils.domain_randomization",
        SimpleNamespace(reset_objects_apart=reset_fn, randomize_light=light_fn),
    )

    def make_cfg():
        ranges = {
            "blue_cup": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0)},
            "pink_cup": {"x": (0.02, 0.05), "y": (0.02, 0.05), "z": (0.0, 0.0)},
        }
        return SimpleNamespace(
            scene=SimpleNamespace(
                blue_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(8.95, 6.52, 1.0))),
                pink_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(9.07, 6.43, 1.0))),
            ),
            events=SimpleNamespace(
                cups=SimpleNamespace(func=reset_fn, params={"pose_ranges": ranges, "min_distance": 0.11}),
                rect_light=SimpleNamespace(
                    func=light_fn,
                    params={
                        "asset_cfg": SimpleNamespace(name="rect_light"),
                        "intensity_range": (4500.0, 5500.0),
                        "color_temperature_range": (5300.0, 5900.0),
                    },
                ),
            ),
        )

    cfg = make_cfg()
    settings = cup_positions.configure(cfg, "near12", lighting="wide", timing="adaptive")
    assert cfg.scene.blue_cup.init_state.pos == (8.90, 6.48, 1.0)
    assert cfg.scene.pink_cup.init_state.pos == (9.10, 6.48, 1.0)
    assert cfg.events.cups.params["pose_ranges"]["blue_cup"] == {
        "x": (-0.12, 0.12),
        "y": (-0.12, -0.03),
        "z": (0.0, 0.0),
    }
    assert cfg.events.cups.params["pose_ranges"]["pink_cup"] == {
        "x": (-0.12, 0.12),
        "y": (-0.12, 0.12),
        "z": (0.0, 0.0),
    }
    assert cfg.events.rect_light.params["intensity_range"] == (2000.0, 9000.0)
    assert cfg.events.rect_light.params["color_temperature_range"] == (2800.0, 7000.0)
    assert settings["mode"] == "near12"
    assert settings["timing"] == "adaptive"

    path = tmp_path / "cup_positions.json"
    path.write_text(json.dumps(settings))
    cup_positions.check_resume(path, cup_positions.configure(make_cfg(), "near12", lighting="wide", timing="adaptive"))
    with pytest.raises(ValueError, match="--cup_positions near12"):
        cup_positions.check_resume(path, cup_positions.configure(make_cfg(), "wide12", lighting="wide", timing="adaptive"))
