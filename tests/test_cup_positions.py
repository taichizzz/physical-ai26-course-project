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
    finally:
        if old_mod is not None:
            sys.modules["simulator.utils.domain_randomization"] = old_mod
        else:
            sys.modules.pop("simulator.utils.domain_randomization", None)
        if had_attr:
            sim_utils.domain_randomization = old_attr
        elif hasattr(sim_utils, "domain_randomization"):
            delattr(sim_utils, "domain_randomization")


def _install_generate_stubs(monkeypatch, tmp_path, *, initial_episodes: int, resume: bool):
    reset_fn = object()
    monkeypatch.setitem(sys.modules, "simulator.utils.domain_randomization", SimpleNamespace(reset_objects_apart=reset_fn))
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
            Tensor=object,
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
            self.app = SimpleNamespace(is_running=lambda: True, is_exiting=lambda: False, close=Mock())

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

    class _FakeStateMachine:
        task_object_names = ()

        def __init__(self):
            self.is_episode_done = True

        def setup(self, env):
            pass

        def reset(self):
            pass

        def success_mask(self, env):
            if hasattr(torch_stub, "tensor"):
                return torch_stub.tensor([True])
            return torch_stub.full((env.num_envs,), True)

    monkeypatch.setitem(
        sys.modules,
        "simulator.datagen.state_machine.cup_stacking",
        SimpleNamespace(CupStackingStateMachine=_FakeStateMachine),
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
            ),
            terminations=SimpleNamespace(time_out=object(), success=object()),
            recorders=SimpleNamespace(),
            use_teleop_device=Mock(),
        )

    monkeypatch.setitem(sys.modules, "isaaclab_tasks.utils", SimpleNamespace(parse_env_cfg=make_env_cfg))

    seen = {}

    class _FakeRecorder:
        def __init__(self, rec_cfg, dataset_cfg, env):
            repo_dir = tmp_path / dataset_cfg.repo_id
            if not resume:
                assert not repo_dir.exists()
            (repo_dir / "meta").mkdir(parents=True, exist_ok=True)
            self.exported_successful_episode_count = 0
            self._dataset_file_handler = SimpleNamespace(get_num_episodes=lambda: initial_episodes)
            self.finalize = Mock()
            seen["recorder_calls"] = seen.get("recorder_calls", 0) + 1

    recorder_cls = Mock(side_effect=_FakeRecorder)
    monkeypatch.setitem(sys.modules, "simulator.utils.lerobot_recorder", SimpleNamespace(LeRobotRecorderManager=recorder_cls))

    def fake_gym_make(task_name, cfg):
        seen["env_cfg"] = cfg
        env = SimpleNamespace(
            num_envs=1,
            device="cpu",
            recorder_manager=SimpleNamespace(),
            termination_manager=SimpleNamespace(active_terms=["success"], set_term_cfg=Mock(), compute=Mock()),
            reset=Mock(),
            close=Mock(),
        )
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
