"""Check Cup Stacking recordings and, optionally, compare two matching rollouts."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from data_verification import RolloutComparison, VerifyResult, compare_store, ingest_dataset, verify_store
from data_verification.figures import save_figures
from data_verification.rollout_log import RolloutLog, read_rollout_log

SPECS = Path(__file__).resolve().parents[1] / "my_specs/cup_stacking"
POSITIONS = SPECS / "object_pose.ttl"
LIGHTING = SPECS / "image_augmentation.ttl"


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def check_dataset(dataset: Path, output: Path, mode: str | None = None):
    info = json.loads((dataset / "meta/info.json").read_text())
    settings = dataset / "meta/cup_positions.json"
    allowed = ("wide", "wide12") if mode == "wide" else (mode,)
    if mode and settings.exists() and json.loads(settings.read_text())["mode"] not in allowed:
        raise ValueError(f"Expected the {mode} dataset at {dataset}. Check meta/cup_positions.json.")

    store, data = ingest_dataset(dataset, output, name=mode)
    count = len(data.episode_indices)
    if info.get("total_episodes", count) != count:
        raise ValueError(
            f"Found {count} episodes in {dataset}, expected {info['total_episodes']}. Check the transfer."
        )
    specs = [POSITIONS]
    if "lighting.rect_light" in info["features"]:
        specs.append(LIGHTING)
    else:
        print(f"{dataset} has no lighting.rect_light column. Skipping the lighting check.")

    # One verify call keeps both sets of figures and findings in the store.
    result = verify_store(store, specs)
    print(f"\n{dataset.name} ({count} saved episodes)")
    for check in result.checks:
        if check.errors:
            raise ValueError("\n".join(check.errors))
        filename = "coverage.json" if check.spec == POSITIONS.stem else "lighting.json"
        save_json(store.root / filename, VerifyResult(checks=[check]).to_dict())
        for axis in check.axes:
            print("\n".join(axis.lines()).rstrip())
        for warning in check.warnings:
            print(f"Warning: {warning.message}")
    save_figures(store.root, result, comparisons=False, label=dataset.name)
    print(f"Reports and maps saved in {store.root}")
    return store, result.checks[0]


def check_trials(default: RolloutLog, wide: RolloutLog):
    for key in ("eval_sha256", "seed"):
        if default.header.get(key) is None or default.header[key] != wide.header.get(key):
            raise ValueError(f"Missing or different {key} in rollout logs.")
    left = {r.index: r for r in default.finished_runs}
    right = {r.index: r for r in wide.finished_runs}
    if not left or left.keys() != right.keys():
        raise ValueError("The logs must contain the same finished trial IDs.")
    for index, run in left.items():
        other = right[index]
        if (
            not {"blue_cup", "pink_cup"} <= run.object_positions.keys()
            or run.object_positions != other.object_positions
        ):
            raise ValueError(f"Missing or different cup positions in trial {index}.")
        if "rect_light" not in run.lighting or run.lighting != other.lighting:
            raise ValueError(f"Missing or different lighting in trial {index}.")


def compare_rollout(store, log: RolloutLog):
    specs = [POSITIONS]
    if store.spec_file(LIGHTING.stem).exists():
        specs.append(LIGHTING)
    result = compare_store(store, specs, [log.path])
    for report in result.checks + result.comparisons:
        if report.errors:
            raise ValueError("\n".join(report.errors))
    print(f"\n{store.name} · {log.name} ({log.successes}/{log.finished} succeeded)")
    for report in result.comparisons:
        save_json(store.root / f"{report.spec}_rollout.json", report.to_dict())
        n = report.runs_in_distribution
        wins = report.successes_in_distribution
        inside = f"{wins}/{n}" if n else "N/A"
        outside = f"{report.successes - wins}/{report.runs - n}" if report.runs > n else "N/A"
        print(f"{report.spec}: {inside} inside coverage, {outside} outside")
        for warning in report.warnings:
            if warning.verifier == "core":
                print(f"Warning: {warning.message}")
    save_figures(store.root, result, checks=False, label=log.name)
    return result.comparisons[0]


def paired_counts(default: RolloutComparison, wide: RolloutComparison):
    trials = {i for i, status in default.statuses.items() if status != "aborted"}
    inside = set(default.inside_runs)
    groups = {
        "overall": trials,
        "inside_default": inside,
        "outside_default": trials - inside,
        "newly_covered": set(wide.inside_runs) - inside,
    }
    results = {}
    for group, ids in groups.items():
        a = {i for i in ids if default.statuses[i] == "succeeded"}
        b = {i for i in ids if wide.statuses[i] == "succeeded"}
        results[group] = {
            "trials": len(ids),
            "default": len(a),
            "wide": len(b),
            "both": len(a & b),
            "default_only": len(a - b),
            "wide_only": len(b - a),
            "neither": len(ids - a - b),
            "trial_ids": sorted(ids),
        }
        if ids:
            print(f"{group}: default {len(a)}/{len(ids)}, wide {len(b)}/{len(ids)}")
        else:
            print(f"{group}: N/A (no trials)")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="One dataset, or the default dataset when comparing")
    parser.add_argument("--wide", type=Path, help="Second dataset recorded with --cup_positions wide or wide12")
    parser.add_argument(
        "--rollouts", nargs="+", type=Path, metavar="LOG", help="One log per dataset, in the same order"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/cup-checks"))
    args = parser.parse_args(argv)
    if args.rollouts and len(args.rollouts) != (2 if args.wide else 1):
        parser.error("Pass one rollout log per dataset, in the same order.")
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix="cups-", dir=args.output)).resolve()
        default, first = check_dataset(args.dataset, folder, "default" if args.wide else None)
        if not args.wide:
            if args.rollouts:
                compare_rollout(default, read_rollout_log(args.rollouts[0]))
            return
        wide, second = check_dataset(args.wide, folder, "wide")
        if args.rollouts:
            if first.num_episodes != second.num_episodes:
                raise ValueError("Use equal numbers of saved demos for the paired comparison.")
            a, b = map(read_rollout_log, args.rollouts)
            check_trials(a, b)
            counts = paired_counts(compare_rollout(default, a), compare_rollout(wide, b))
            save_json(folder / "paired.json", counts)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
