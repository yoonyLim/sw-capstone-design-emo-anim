import json
import unittest

import numpy as np

from limb_training.emotion_motion_eval import evaluate, swaps
from limb_training.speech_metrics import evaluate as speech_evaluate


class EmotionMotionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.motion = rng.standard_normal((90, 96)).astype(np.float32)
        self.data = dict(motion=self.motion, lengths=np.array([25, 30, 35]),
                         speakers=["6", "6", "11"], recordings=["a", "b", "c"])
        self.labels = np.array([0, 0, 3])
        self.static = np.repeat(self.motion[[0, 25, 55]], self.data["lengths"], axis=0)

    def test_macro_matches_equal_class_weight_with_uneven_recording_counts(self):
        pred = self.motion.copy()
        pred[55:] = self.static[55:]
        report = evaluate(self.data, self.labels, {"audio": pred, "oracle": self.motion,
                                                  "oracle_shuffled": pred})
        json.dumps(report, allow_nan=False)
        audio = report["models"]["audio"]
        self.assertEqual(audio["macro"]["classes"], 2)
        self.assertEqual(audio["macro"]["timing_classes"], 1)
        self.assertEqual(audio["by_emotion"]["neutral"]["recordings"], 2)
        self.assertIsNone(audio["by_emotion"]["sadness"]["timing_corr"])
        self.assertAlmostEqual(audio["macro"]["timing_corr"], 1.)
        for metric in ("speed_mae_m_s", "spread_mae_mm", "activity_mae"):
            expected = audio["by_emotion"]["sadness"][metric] / 2
            self.assertGreater(expected, 0.)
            self.assertAlmostEqual(audio["macro"][metric], expected)
            self.assertEqual(report["models"]["oracle"]["macro"][metric], 0.)
            change = report["comparisons"]["oracle_minus_oracle_shuffled"][metric]
            self.assertAlmostEqual(change["delta"], -expected)
            np.testing.assert_allclose(change["interval_95"], [-expected, -expected])
        self.assertEqual(report["comparisons"]["oracle_minus_audio"]["timing_corr"]["recordings"], 2)

    def test_speed_and_timing_match_existing_evaluator_without_boundary_differences(self):
        pred = np.roll(self.motion, 4, axis=0)
        report = evaluate(self.data, self.labels, {"audio": pred, "embedding": self.static})
        static = report["models"]["embedding"]["macro"]
        self.assertEqual(static["speed_m_s"], 0.)
        self.assertAlmostEqual(static["spread_mm"], 0.)
        self.assertIsNone(static["timing_corr"])
        baseline = speech_evaluate(pred.reshape(-1, 16, 6), self.motion.reshape(-1, 16, 6),
                                   self.motion[0].reshape(16, 6), self.data["lengths"],
                                   self.data["speakers"], self.data["recordings"])
        for old, new in zip(baseline["per_recording"], report["models"]["audio"]["per_recording"]):
            for metric in ("speed_m_s", "true_speed_m_s", "timing_corr", "active_fraction"):
                self.assertAlmostEqual(old[metric], new[metric])

    def test_same_speech_swaps_and_zero_change(self):
        predictions = {"neutral": self.static, "happiness": self.motion, "sadness": self.static}
        result = swaps(predictions, self.data["lengths"], self.data["speakers"], self.data["recordings"])
        json.dumps(result, allow_nan=False)
        pairs = result["pairs"]
        for key in ("speed_delta_m_s", "spread_delta_mm", "wrist_displacement_mm"):
            self.assertEqual(pairs["sadness_minus_neutral"][key], 0.)
            self.assertGreater(pairs["happiness_minus_neutral"][key], 0.)
        self.assertEqual(pairs["happiness_minus_neutral"]["faster_recordings"], 3)
        self.assertLess(pairs["sadness_minus_happiness"]["speed_delta_m_s"], 0.)

    def test_scripted_contrast_uses_matching_speaker_and_excludes_conversation(self):
        data = dict(self.data, speakers=["6", "6", "6"],
                    recordings=["6/6_a_0_1_1", "6/6_a_1_1_1", "6/6_a_0_85_85"])
        report = evaluate(data, self.labels, {"audio": self.static})
        model = report["models"]["audio"]
        scored = model["vs_neutral"]
        self.assertEqual(scored["scripted_recordings"], 2)
        self.assertEqual(len(model["per_recording"]), 3)
        first, _, last = model["per_recording"]
        for metric in ("speed_m_s", "spread_mm", "active_fraction"):
            truth = last["true_" + metric] - first["true_" + metric]
            self.assertAlmostEqual(scored["macro"]["true_" + metric], truth)
            self.assertAlmostEqual(scored["macro"]["error_" + metric], abs(truth))

    def test_reject_unverified_or_misaligned_inputs(self):
        with self.assertRaises(ValueError):
            evaluate(self.data, [-1, 0, 3], {"audio": self.motion})
        with self.assertRaises(ValueError):
            evaluate(self.data, self.labels, {"audio": self.motion[:-1]})
        with self.assertRaises(ValueError):
            evaluate(dict(self.data, recordings=["a", "a", "b"]), self.labels, {"audio": self.motion})
