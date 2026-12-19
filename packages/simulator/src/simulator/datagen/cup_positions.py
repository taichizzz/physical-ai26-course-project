"""Starting positions, lighting, timing, and attempt logging for Cup Stacking."""

import json
from pathlib import Path

POSITION_MODES = ("default", "wide", "wide12", "near12")
LIGHTING_MODES = ("default", "wide")
TIMING_MODES = ("fixed", "adaptive")
# Restricts blue_cup to y in [6.36, 6.45] around 6.48 (failing near-row starts plus 1 cm margin).
NEAR12_BLUE_Y_OFFSETS = (-0.12, -0.03)
WIDE_LIGHTING_INTENSITY = (2000.0, 9000.0)
WIDE_LIGHTING_TEMPERATURE = (2800.0, 7000.0)


def configure(env_cfg, mode: str, lighting: str = "default", timing: str | None = None) -> dict:
    if mode not in POSITION_MODES:
        raise ValueError(f"Unknown cup_positions mode: {mode!r}")
    if lighting not in LIGHTING_MODES:
        raise ValueError(f"Unknown cup_lighting mode: {lighting!r}")
    if timing is not None and timing not in TIMING_MODES:
        raise ValueError(f"Unknown cup_timing mode: {timing!r}")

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
    if mode in ("wide", "wide12", "near12"):
        half = 0.10 if mode == "wide" else 0.12
        env_cfg.scene.blue_cup.init_state.pos = (8.90, 6.48, 1.0)
        env_cfg.scene.pink_cup.init_state.pos = (9.10, 6.48, 1.0)
        for name in ("blue_cup", "pink_cup"):
            ranges[name] = {**ranges[name], "x": (-half, half), "y": (-half, half)}
        if mode == "near12":
            ranges["blue_cup"]["y"] = NEAR12_BLUE_Y_OFFSETS

    if lighting == "wide":
        from simulator.utils.domain_randomization import randomize_light

        lights = [
            event for event in vars(env_cfg.events).values()
            if getattr(event, "func", None) is randomize_light
            and getattr((getattr(event, "params", None) or {}).get("asset_cfg"), "name", None) == "rect_light"
        ]
        if len(lights) != 1:
            raise ValueError(f"Expected one rect_light reset event, found {len(lights)}")
        lights[0].params["intensity_range"] = WIDE_LIGHTING_INTENSITY
        lights[0].params["color_temperature_range"] = WIDE_LIGHTING_TEMPERATURE

    settings = {"mode": mode, "min_distance": params["min_distance"]}
    for name in ("blue_cup", "pink_cup"):
        settings[name] = {
            "position": list(getattr(env_cfg.scene, name).init_state.pos),
            "offsets": {axis: list(bounds) for axis, bounds in ranges[name].items()},
        }
    # Omit default lighting and fixed timing so legacy cup_positions.json files resume unchanged.
    if lighting != "default":
        settings["lighting"] = {
            "mode": lighting,
            "intensity_range": list(WIDE_LIGHTING_INTENSITY),
            "color_temperature_range": list(WIDE_LIGHTING_TEMPERATURE),
        }
    if timing not in (None, "fixed"):
        settings["timing"] = timing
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
    if mode in POSITION_MODES and mode != settings["mode"]:
        raise ValueError(f"Resume this dataset with --cup_positions {mode} or use a new dataset.")
    if isinstance(saved, dict):
        saved_lighting = saved.get("lighting")
        saved_light = saved_lighting.get("mode", "default") if isinstance(saved_lighting, dict) else "default"
        cur_lighting = settings.get("lighting")
        cur_light = cur_lighting.get("mode", "default") if isinstance(cur_lighting, dict) else "default"
        if saved_light != cur_light:
            raise ValueError(f"Resume this dataset with --cup_lighting {saved_light} or use a new dataset.")

        saved_timing = saved.get("timing", "fixed")
        cur_timing = settings.get("timing", "fixed")
        if saved_timing != cur_timing:
            raise ValueError(f"Resume this dataset with --cup_timing {saved_timing} or use a new dataset.")
    if saved != settings:
        raise ValueError(f"Cup positions differ from {path}. Use the original settings or start a new dataset.")


def attempt_log_path(args) -> Path | None:
    if getattr(args, "attempt_log", None):
        return Path(args.attempt_log)
    if getattr(args, "record", False) and getattr(args, "task", None) == "HCIS-CupStacking-SingleArm-v0":
        if args.use_lerobot_recorder:
            return settings_path(args).with_name("attempts.jsonl")
        return Path(f"{args.dataset_file}.attempts.jsonl")
    return None


class AttemptLogWriter:
    """Append-only JSON Lines writer for per-attempt data generation records."""

    def __init__(self, path: str | Path, header: dict, append: bool = False) -> None:
        self.path = Path(path)
        if not append and self.path.exists():
            raise FileExistsError(f"Attempt log already exists: {self.path}. Choose a new path or pass --resume.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session = 1
        self.next_attempt = 1

        appending = append and self.path.exists() and self.path.stat().st_size > 0
        if appending:
            records = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
            prior_headers = sum(1 for record in records if record.get("type") == "header")
            self.session = prior_headers + 1 if prior_headers > 0 else 2
            attempts = [record.get("attempt") for record in records if record.get("type") == "attempt"]
            int_attempts = [attempt for attempt in attempts if isinstance(attempt, int)]
            self.next_attempt = (max(int_attempts) + 1) if int_attempts else (len(attempts) + 1)

        self._file = self.path.open("a" if appending else "w")
        # Always write a session header (including on --resume) so every session's seed is recorded.
        self._write({"type": "header", "version": 1, "session": self.session, **header})
        self._file.flush()

    def write_attempt(
        self,
        attempt: int,
        env_id: int,
        status: str,
        steps: int | None,
        aborted_fall: bool,
        factors: dict | None,
        final_object_position: dict | None,
        phase_steps: list[int] | None = None,
    ) -> None:
        """Write one attempt outcome line and flush immediately."""
        record = {
            "type": "attempt",
            "session": self.session,
            "attempt": attempt,
            "env_id": env_id,
            "status": status,
            "steps": steps,
            "aborted_fall": aborted_fall,
            "factors": factors,
            "final_object_position": final_object_position,
        }
        if phase_steps is not None:
            record["phase_steps"] = list(phase_steps)
        self._write(record)
        self._file.flush()
        self.next_attempt = max(self.next_attempt, attempt + 1)

    def close(self) -> None:
        """Close the log file if still open."""
        if not self._file.closed:
            self._file.close()

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record) + "\n")
