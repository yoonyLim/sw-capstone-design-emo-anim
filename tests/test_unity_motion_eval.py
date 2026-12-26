"""Numerical fixtures for the raw Unity-to-BEAT panel reader and silence blending."""
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from limb_training.unity_motion_eval import differences, faded_prediction, read_playback
from preprocessing.motion import quaternion_to_6d


class TestUnityPlayback(unittest.TestCase):
    def test_joint_order_reflection_and_bin_centres(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tracks.bin"
            for count in (1, 2):
                q = Rotation.random(count * 12 * 16, random_state=19).as_quat().reshape(count, 12, 16, 4)
                raw = (q * [-1, -1, 1, 1]).astype("<f4")
                path.write_bytes(struct.pack("<i", 12) + raw.tobytes())
                tracks = read_playback(path, 12, count)
                np.testing.assert_allclose(tracks, quaternion_to_6d(q[:, [2, 6, 10]]), atol=1e-6)
                with self.assertRaises(ValueError):
                    read_playback(path, 16, count)
                raw[:, 2, 4] = 0
                path.write_bytes(struct.pack("<i", 12) + raw.tobytes())
                with self.assertRaises(ValueError):
                    read_playback(path, 12, count)

    def test_silence_and_edges(self):
        base = Rotation.identity(16).as_quat()
        active = np.tile(Rotation.from_euler("x", 60, degrees=True).as_quat(), (32, 16, 1))
        poses = quaternion_to_6d(active)
        silent = faded_prediction(np.zeros((32, 12)), poses, base)
        rest = quaternion_to_6d(np.tile(base, (len(active), 1, 1)))
        self.assertLess(differences(silent, rest)["max_deg"], 1e-5)
        output = faded_prediction(np.ones((32, 12)), poses, base)
        self.assertLess(differences(output[6:-6], poses[6:-6])["max_deg"], 1e-4)
        for i, distance in ((0, 2), (-1, 1)):
            t = distance / 24
            expected = 60 * t*t * (3-2*t)
            self.assertAlmostEqual(differences(output[i], rest[i])["mean_deg"], expected, places=4)
