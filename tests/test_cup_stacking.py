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
