"""Synthetic checks for paired endpoint and intensity calculations."""
import unittest

import numpy as np

from limb_training import eval_limb_specific as ev
from limb_training.embedding_evidence import estimates
from limb_training.speech_metrics import FPS


class LimbEvaluationTests(unittest.TestCase):
    def test_anatomical_side_and_recording_boundary(self):
        # RightForeArm (joint 11) rotates while the left chain stays fixed.
        x = np.tile([1., 0., 0., 0., 1., 0.], (8, 16, 1))
        t = np.array([0., .2, .4, .6, 2., 2., 2., 2.])
        c, s = np.cos(t), np.sin(t)
        x[:, ev.JOINTS.index(11), :2] = np.stack([c, -s], axis=1)
        x[:, ev.JOINTS.index(11), 3:5] = np.stack([s, c], axis=1)
        motion, rest = ev._arms(x, [4, 4])
        self.assertGreater(motion["right_speed_m_s"], 0)
        self.assertLess(motion["left_speed_m_s"], 1e-12)
        self.assertGreater(motion["right_spread_mm"], 0)
        self.assertLess(rest["right_speed_m_s"], 1e-12)
        self.assertLess(rest["right_spread_mm"], 1e-12)

    def test_paired_correlations_match_previous_intensity_protocol(self):
        rng = np.random.default_rng(77)
        groups = np.repeat(["6", "11", "14"], [9, 11, 5])
        truth = rng.normal(size=len(groups))
        values = {m: rng.normal(size=len(groups)) for m in ev.MODELS}
        old = estimates(dict(automatic=values["limb"], off=values["off"], previous=values["separated"],
                             shuffled=values["shuffled"]), truth, groups, np.random.default_rng(2026))
        new = ev._centered_correlations(dict(both=dict(values, recorded=truth)), groups,
                                       np.random.default_rng(2026), 5000)["both"]
        for a, b in (("automatic", "limb"), ("previous", "separated"), ("automatic_minus_off", "limb_minus_off")):
            self.assertAlmostEqual(new[b]["estimate"], old[a]["estimate"])
            np.testing.assert_allclose(new[b]["interval_95"], old[a]["interval_95"])

    def test_swapped_arms_have_wrong_imbalance_even_with_correct_bilateral_motion(self):
        rows = []
        for i in range(8):
            speed = (i + 1) / FPS
            rows.append(dict(recording_id=f"6_a_0_{i}_{i}", speaker_id="6", speed_m_s=speed,
                             spread_mm=100*speed, left_speed_m_s=.1, right_speed_m_s=2*speed-.1,
                             left_spread_mm=10., right_spread_mm=200*speed-10.,
                             true_speed_m_s=speed, true_spread_mm=100*speed, true_left_speed_m_s=2*speed-.1,
                             true_right_speed_m_s=.1, true_left_spread_mm=200*speed-10., true_right_spread_mm=10.))
        runs = [{m: rows for m in ev.MODELS}] * 2
        result = ev._intensity(runs, samples=64)["all"]
        self.assertAlmostEqual(result["both"]["limb"]["estimate"], 1.)
        self.assertAlmostEqual(result["left_minus_right"]["limb"]["estimate"], -1.)
        self.assertEqual(result["imbalance"]["limb"]["dominance_agreement"], 0.)
        self.assertEqual(result["left_minus_right"]["limb_minus_off"]["interval_95"], [0., 0.])
