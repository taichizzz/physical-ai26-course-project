"""Starting positions for scripted Cup Stacking recordings."""

import json
from pathlib import Path


def configure(env_cfg, mode: str) -> dict:
    if mode not in ("default", "wide"):
        raise ValueError(f"Unknown cup_positions mode: {mode!r}")

    from simulator.utils.domain_randomization import reset_objects_apart

    # The task has already registered its reset event by the time parse_env_cfg returns.
    resets = [
        event for event in vars(env_cfg.events).values()
        if getattr(event, "func", None) is reset_objects_apart
    ]
    if len(resets) != 1:
        raise ValueError(f"Expected one cup reset event, found {len(resets)}")

    params = resets[0].params
    ranges = params["pose_ranges"]
    if mode == "wide":
        env_cfg.scene.blue_cup.init_state.pos = (8.90, 6.48, 1.0)
        env_cfg.scene.pink_cup.init_state.pos = (9.10, 6.48, 1.0)
        for name in ("blue_cup", "pink_cup"):
            ranges[name] = {**ranges[name], "x": (-0.10, 0.10), "y": (-0.10, 0.10)}

    settings = {"mode": mode, "min_distance": params["min_distance"]}
    for name in ("blue_cup", "pink_cup"):
        settings[name] = {
            "position": list(getattr(env_cfg.scene, name).init_state.pos),
            "offsets": {axis: list(bounds) for axis, bounds in ranges[name].items()},
        }
    return settings


def settings_path(args) -> Path:
    if args.use_lerobot_recorder:
        from lerobot.utils.constants import HF_LEROBOT_HOME

        if not args.lerobot_dataset_repo_id:
            raise ValueError("Set --lerobot_dataset_repo_id when recording with LeRobot.")
        return Path(HF_LEROBOT_HOME) / args.lerobot_dataset_repo_id / "meta" / "cup_positions.json"
    return Path(f"{args.dataset_file}.cup_positions.json")


def check_resume(path: Path, settings: dict) -> None:
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot verify cup positions in {path}. Check the file or start a new dataset.") from exc
    mode = saved.get("mode") if isinstance(saved, dict) else None
    if mode in ("default", "wide") and mode != settings["mode"]:
        raise ValueError(f"Resume this dataset with --cup_positions {mode} or use a new dataset.")
    if saved != settings:
        raise ValueError(f"Cup positions differ from {path}. Use the original settings or start a new dataset.")
