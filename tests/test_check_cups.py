import json
import sys
from copy import deepcopy
from itertools import product
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_verification.dataset import LIGHTING_NAMES
from data_verification.rollout_log import ROLLOUT_LOG_VERSION, read_rollout_log
from test_object_position_coverage import write_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_cups  # noqa: E402


def recording(root, offsets, lighting=True):
    episodes = {
        i: {"blue_cup": [(8.9 + x, 6.48 + y)], "pink_cup": [(9.1 + x, 6.48 + y)]}
        for i, (x, y) in enumerate(offsets)
    }
    write_dataset(root, episodes, frames=2)
    if lighting:
        path = root / "meta/info.json"
        info = json.loads(path.read_text())
        info["features"]["lighting.rect_light"] = {"dtype": "float32", "shape": [2], "names": LIGHTING_NAMES}
        path.write_text(json.dumps(info))
        shard = next(root.glob("data/**/*.parquet"))
        # The second frame should never count as another starting light.
        lights = [[5000.0, 5500.0], [2600.0, 3100.0]] * len(episodes)
        table = pq.read_table(shard).append_column("lighting.rect_light", pa.array(lights))
        pq.write_table(table, shard)
    return root


def rollout(path, wins):
    header = {
        "type": "header",
        "version": ROLLOUT_LOG_VERSION,
        "eval_file": "eval/cup_stacking_eval.py",
        "eval_sha256": "a" * 64,
        "seed": 42,
    }
    rows = [header]
    for i, x in enumerate([0, 0.07, -0.07, 0]):
        rows.append(
            {
                "type": "episode",
                "episode": i,
                "status": "succeeded" if i in wins else "failed",
                "factors": {
                    "object_position": {"blue_cup": [8.9 + x, 6.48, 1], "pink_cup": [9.1 + x, 6.48, 1]},
                    "lighting": {"rect_light": [3000, 4000] if i == 0 else [5000, 5500]},
                },
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_cup_reports_and_paired_trials(tmp_path):
    grid = list(product([-0.07, 0, 0.07], repeat=2))
    default = recording(tmp_path / "default", [(0, 0)] * 18)
    wide = recording(tmp_path / "wide", grid * 2)
    left = rollout(tmp_path / "default.jsonl", {0, 3})
    right = rollout(tmp_path / "wide.jsonl", {0, 1})
    output = tmp_path / "checks"
    check_cups.main(
        [str(default), "--wide", str(wide), "--rollouts", str(left), str(right), "--output", str(output)]
    )

    (folder,) = output.iterdir()
    for mode in ("default", "wide"):
        store = folder / mode
        positions = json.loads((store / "coverage.json").read_text())
        assert positions["passed"] == (mode == "wide")
        cups = positions["checks"][0]["axes"][0]["coverage"]
        assert {c["object_name"] for c in cups} == {"blue_cup", "pink_cup"}
        if mode == "wide":
            assert all(c["counts"] == [[2, 2, 2]] * 3 for c in cups)
        lighting = json.loads((store / "lighting.json").read_text())
        light = lighting["checks"][0]["axes"][0]["coverage"][0]
        assert not lighting["passed"] and light["counts"] == [[0, 0, 0], [0, 18, 0]]
        report = json.loads((store / "image_augmentation_rollout.json").read_text())
        assert report["inside_runs"] == [1, 2, 3]
        rect = report["axes"][0]["lights"][0]
        assert rect["req"]["i0"] == 2500 and rect["counts"] == {"4": 18}
        assert rect["cells"]["1,1"]["runs"] == 3
        assert len(list((store / "figures").glob("*.png"))) == 3
        assert len(list((store / "figures/compare").glob("*.png"))) == 3

    paired = json.loads((folder / "paired.json").read_text())
    assert paired["inside_default"]["trial_ids"] == [0, 3]
    assert paired["outside_default"]["trial_ids"] == [1, 2]
    assert paired["newly_covered"]["wide_only"] == 1
    assert paired["overall"]["default_only"] == paired["overall"]["both"] == paired["overall"]["neither"] == 1


def test_reject_swapped_dataset_and_partial_transfer(tmp_path):
    dataset = recording(tmp_path / "demo", [(0, 0)])
    (dataset / "meta/cup_positions.json").write_text(json.dumps({"mode": "wide"}))
    with pytest.raises(ValueError, match="Expected the default"):
        check_cups.check_dataset(dataset, tmp_path / "checks", "default")
    (dataset / "meta/cup_positions.json").write_text(json.dumps({"mode": "wide12"}))
    check_cups.check_dataset(dataset, tmp_path / "checks_wide12", "wide")
    with pytest.raises(ValueError, match="Expected the default"):
        check_cups.check_dataset(dataset, tmp_path / "checks_default", "default")
    info = dataset / "meta/info.json"
    info.write_text(json.dumps({**json.loads(info.read_text()), "total_episodes": 2}))
    with pytest.raises(ValueError, match="expected 2"):
        check_cups.check_dataset(dataset, tmp_path / "checks")


def test_one_start_per_square_is_too_few(tmp_path, capsys):
    dataset = recording(tmp_path / "pilot", product([-0.07, 0, 0.07], repeat=2), lighting=False)
    store, positions = check_cups.check_dataset(dataset, tmp_path / "checks")
    assert len(positions.violations) == 18
    assert "Skipping the lighting check" in capsys.readouterr().out
    assert not (store.root / "lighting.json").exists()


@pytest.mark.parametrize("change", ["seed", "eval_sha256", "positions", "lighting", "trial IDs"])
def test_reject_mismatched_trials(tmp_path, change):
    left = read_rollout_log(rollout(tmp_path / "a.jsonl", {1}))
    right = deepcopy(left)
    if change in ("seed", "eval_sha256"):
        del right.header[change]
    elif change == "trial IDs":
        right.runs[0].status = "aborted"
    elif change == "positions":
        right.runs[0].factors["object_position"]["pink_cup"][0] += 0.01
    else:
        right.runs[0].factors["lighting"]["rect_light"][0] += 1
    with pytest.raises(ValueError, match=change):
        check_cups.check_trials(left, right)
