import json
from pathlib import Path
import unittest

import torch

from limb_training.conditioned import ConditionedMotion
from limb_training.models import LimbAutoencoder


class ConditionedMotionTest(unittest.TestCase):
    def test_target_and_part_controls_preserve_disabled_outputs(self):
        torch.set_num_threads(2)
        mapping = json.loads((Path(__file__).resolve().parents[1] / "assets/skeletons/body_parts.json").read_text())
        stats = {"rotations_6d_mean": torch.zeros(75, 6), "rotations_6d_std": torch.ones(75, 6),
                 "root_velocity_mean": torch.zeros(3), "root_velocity_std": torch.ones(3)}
        model = ConditionedMotion(LimbAutoencoder(mapping, stats, width=8))
        motion = torch.randn(2, 12, 75, 6)
        velocity = torch.zeros(2, 12, 3)
        source = torch.tensor([0, 1])
        target = torch.tensor([2, 1])
        baseline = model.baseline(motion, velocity)
        self.assertTrue(torch.equal(model(motion, velocity, source, target), baseline))

        part = "left_arm"
        with torch.no_grad():
            model.adapters[part][-1].bias.fill_(0.2)
        strengths = torch.tensor([float(name == part) for name in model.adapters])
        output = model(motion, velocity, source, target, strengths)
        selected = model.baseline.left_arm_outputs
        disabled = sorted(set(range(75)) - set(selected.tolist()))
        self.assertTrue(torch.equal(output[1], baseline[1]))
        self.assertTrue(torch.equal(output[0, :, disabled], baseline[0, :, disabled]))
        self.assertFalse(torch.equal(output[0, :, selected], baseline[0, :, selected]))
        output[0].sum().backward()
        self.assertTrue(all(parameter.grad is None for parameter in model.baseline.parameters()))


if __name__ == "__main__":
    unittest.main()
