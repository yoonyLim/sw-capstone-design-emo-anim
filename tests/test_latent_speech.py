import json
import unittest

import torch

from limb_training.config import PROJECT_ROOT
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.models import LimbAutoencoder
from limb_training.speech_latents import PARTS, WIDTH, encode_recording
from limb_training.speech_pairs import JOINTS
from limb_training.train_latent_speech import LatentSpeech


class LatentSpeechTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        stats = dict(rotations_6d_mean=torch.zeros(75, 6), rotations_6d_std=torch.ones(75, 6),
                     root_velocity_mean=torch.zeros(3), root_velocity_std=torch.ones(3))
        parts = json.loads((PROJECT_ROOT / "assets/skeletons/body_parts.json").read_text())
        self.ae = LimbAutoencoder(parts, stats).eval()
        self.motion = torch.randn(2, 64, 75, 6)
        self.velocity = torch.randn(2, 64, 3)
        self.net = LatentSpeech(self.ae.parts, torch.zeros(192), torch.ones(192),
                                torch.zeros(96), torch.ones(96))
        self.net.decoders.load_state_dict(self.ae.decoders.state_dict())

    def test_all_decoders_and_joint_order_match_autoencoder(self):
        codes = self.ae.encode(self.motion, self.velocity)
        z = torch.cat([codes[name] for name in PARTS], dim=1)
        self.assertEqual(z.shape, (2, len(PARTS) * WIDTH, 16))
        torch.testing.assert_close(self.ae.decode(codes, 64), self.ae(self.motion, self.velocity))
        raw = self.ae.decode(codes, 16)
        torch.testing.assert_close(self.net.decode(z, full_body=True), raw)
        projected = rotation_6d_to_matrix(raw[:, :, JOINTS])[..., :2, :].flatten(2)
        torch.testing.assert_close(self.net.decode(z).transpose(1, 2), projected)

    def test_ragged_training_windows_keep_bin_alignment(self):
        motion, velocity = self.motion.flatten(0, 1), self.velocity.flatten(0, 1)
        for count in (1, 8, 15, 16, 17, 31):
            n = count * 4 - 1
            encoded = encode_recording(self.ae, motion[:n], velocity[:n], count)
            self.assertEqual(encoded.shape, (count, len(PARTS) * WIDTH))
            self.assertTrue(torch.isfinite(encoded).all())
        # The second central crop spans source frames 32 to 63 in context 16 to 79.
        reference = self.ae.encode(motion[None, 16:80], velocity[None, 16:80])
        expected = torch.cat([reference[name] for name in PARTS], dim=1)[0, :, 4:12].T
        torch.testing.assert_close(encoded[8:16], expected)

    def test_only_audio_network_trains_and_no_motion_input_is_needed(self):
        x = torch.randn(2, 12, 47)
        poses, z = self.net(x, return_codes=True)
        self.assertEqual(poses.shape, (2, 96, 47))
        self.assertEqual(z.shape, (2, 192, 47))
        self.assertFalse(torch.equal(poses[0], poses[1]))
        poses.mean().backward()
        self.assertGreater(self.net.audio[0].weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.net.decoders.parameters()))
        self.assertEqual(self.net(x[:, :, :1]).shape, (2, 96, 1))
