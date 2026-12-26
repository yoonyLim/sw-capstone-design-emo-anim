import unittest

import torch

from limb_training.evaluate import sample_metrics, Totals
from limb_training.losses import reconstruction_loss


class EvaluationTests(unittest.TestCase):
    def test_per_window_losses_match_training_loss_and_velocity_error(self):
        torch.manual_seed(4)
        target = torch.randn(3, 8, 3, 6)
        predicted = target + torch.randn_like(target) * 0.1
        parts = {"torso": {"output_indices": [0]}, "leg": {"output_indices": [1, 2]}}
        offsets = torch.tensor([[0., 0., 0.], [0., -1., 0.], [0., 0., 0.1]]).expand(3, -1, -1)
        batch = {"motion": target, "offsets": offsets, "root_translation": torch.zeros(3, 8, 3)}
        weights = {"rotation": 1., "feature": .1, "position": 1., "velocity": .01}
        metrics = sample_metrics(predicted, batch, [-1, 0, 1], parts, 60, weights, [1, 2])
        loss, _ = reconstruction_loss(predicted, target, offsets, [-1, 0, 1], parts, 60, weights)
        torch.testing.assert_close(metrics["loss"].mean(), loss)
        self.assertTrue((metrics["leg_velocity_error_m_s"] > 0).all())
        exact = sample_metrics(target, batch, [-1, 0, 1], parts, 60, weights, [1, 2])
        torch.testing.assert_close(exact["loss"], torch.zeros(3))
        torch.testing.assert_close(exact["leg_velocity_error_m_s"], torch.zeros(3))

    def test_contact_speed_uses_contact_count_instead_of_window_mean(self):
        totals = Totals()
        totals.add({"loss": 1., "contact_steps": 1., "pred_contact_horizontal_speed_sum": 1., "true_contact_horizontal_speed_sum": .01})
        totals.add({"loss": 3., "contact_steps": 3., "pred_contact_horizontal_speed_sum": 0., "true_contact_horizontal_speed_sum": .03})
        result = totals.report()
        self.assertEqual(result["loss"], 2.)
        self.assertEqual(result["predicted_contact_slide_m_s"], .25)
        self.assertEqual(result["original_contact_slide_m_s"], .01)


if __name__ == "__main__":
    unittest.main()
