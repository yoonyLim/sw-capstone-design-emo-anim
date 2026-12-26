import unittest

import torch

from limb_training.export_reconstruction import reconstruct_clip
from limb_training.geometry import rotation_6d_to_matrix


class IdentityModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.window_lengths = []

    def forward(self, motion, root_velocity):
        self.window_lengths.append(motion.shape[1])
        return motion


class LongExportTests(unittest.TestCase):
    def test_overlapping_windows_preserve_motion_and_cover_irregular_tail(self):
        for frames in (17, 64, 65, 1799, 1800):
            with self.subTest(frames=frames):
                angles = torch.linspace(-2, 2, frames)
                motion = torch.stack((angles.cos(), -angles.sin(), torch.zeros(frames),
                                      angles.sin(), angles.cos(), torch.zeros(frames)), -1)[:, None, :]
                model = IdentityModel()
                output = reconstruct_clip(model, motion, torch.zeros(frames, 3), 64, "cpu")
                self.assertEqual(output.shape, (frames, 1, 3, 3))
                self.assertTrue(all(length == 64 for length in model.window_lengths))
                torch.testing.assert_close(output, rotation_6d_to_matrix(motion), atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(torch.linalg.det(output), torch.ones(frames, 1))


if __name__ == "__main__":
    unittest.main()
