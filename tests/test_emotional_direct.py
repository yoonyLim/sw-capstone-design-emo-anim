"""Invariants for the matched speech-to-motion conditioning experiment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from limb_training.evaluate_emotional_direct import shuffle_indices
from limb_training.generate_emotional_direct import save_bvh
from limb_training.speech_features import FEATURES
from limb_training.speech_pairs import JOINTS
from limb_training.train_emotional_direct import EmotionDirect, WIDTH, matched, vectors
from preprocessing.motion import read_motion


class TestDirectEmotion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)

    def test_zero_modulation_matches_direct(self):
        net = EmotionDirect()
        x = torch.randn(3, FEATURES, 72)
        code = torch.randn(3, WIDTH, 1)
        inputs = torch.cat((x, code.expand(-1, -1, x.size(2))), dim=1)
        torch.testing.assert_close(net(inputs), net.backbone(x))
        net(inputs).square().mean().backward()
        self.assertTrue(all(m.weight.grad.abs().sum() > 0 for m in net.mods))
        with torch.no_grad():
            net.mods[0].weight[64:, 0] = 1.
        self.assertFalse(torch.allclose(net(inputs), net.backbone(x)))
        inputs[:, FEATURES:] = 0
        torch.testing.assert_close(net(inputs), net.backbone(x))

    def test_control_ignores_labels(self):
        cache = dict(recordings=["a", "b"], embedding=np.ones((2, WIDTH), np.float32),
                     oracle=np.eye(8, dtype=np.float32)[[0, 3]])
        np.testing.assert_equal(vectors("audio", cache), 0)
        for mode in ("oracle", "embedding"):
            np.testing.assert_allclose(np.linalg.norm(vectors(mode, cache), axis=1), 1.)
        before = vectors("embedding", cache)
        cache["oracle"][:] = 0
        np.testing.assert_array_equal(before, vectors("embedding", cache))

    def test_cut_lengths(self):
        data = dict(recordings=np.array(["a", "b", "c"]), speakers=np.array(["1", "1", "2"]),
                    lengths=np.array([4, 2, 6]), speech=np.arange(12), motion=np.arange(12))
        keep = np.array([0, 2])
        cache = dict(indices=keep, recordings=data["recordings"][keep], speakers=data["speakers"][keep],
                     starts=np.array([1, 0]), stops=np.array([3, 5]))
        result = matched(data, cache)
        np.testing.assert_array_equal(result["lengths"], [2, 5])
        np.testing.assert_array_equal(result["motion"], [1, 2, 6, 7, 8, 9, 10])
        np.testing.assert_array_equal(result["speech"], result["motion"])
        cache["stops"][1] += 2
        with self.assertRaises(ValueError):
            matched(data, cache)

    def test_shuffle_preserves_speaker(self):
        speakers = np.array(["d", "e", "e", "d", "e", "d", "d"])
        ids = shuffle_indices(speakers)
        np.testing.assert_array_equal(speakers, speakers[ids])
        self.assertEqual(set(ids), set(range(len(ids))))
        self.assertTrue(np.all(ids != np.arange(len(ids))))

    def test_motion_export(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "test.bvh"
            poses = np.tile([1., 0., 0., 0., 1., 0.], (16, len(JOINTS), 1))
            poses[4, 9, 1] += .2
            save_bvh(poses, output)
            header, channels = read_motion(output)
            self.assertAlmostEqual(header["fps"], 15)
            self.assertEqual(len(channels), 16)
            self.assertGreater(np.max(np.ptp(channels, axis=0)), 1)
