"""Synthetic tests for per-part latent modulation before decoding."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from limb_training.limb_specific import BODY, WIDTH, condition, apply_filter
from limb_training.train_limb_specific import LocalAffine, response_matrix
from limb_training.generate_emotional_direct import save_bvh


class LimbConditionTests(unittest.TestCase):
    def setUp(self):
        self.z = torch.linspace(-1., 1., 7).expand(1, (1 + len(BODY)) * WIDTH, -1).clone()
        self.params = {k: torch.zeros(len(BODY) * WIDTH, 64) for k in ("scale", "shift")}
        self.params["scale"][:, 0] = 2.
        self.params["shift"][:, 0] = -1.
        self.code = torch.eye(64)[0]

    def test_zero_vector_and_disabled_parts_are_exact_identity(self):
        self.assertTrue(torch.equal(condition(self.z, torch.zeros_like(self.code), self.params), self.z))
        self.assertTrue(torch.equal(condition(self.z, self.code, self.params, [False] * len(BODY)), self.z))

    def test_switch_changes_only_selected_local_channels(self):
        for i, part in enumerate(BODY):
            with self.subTest(part=part):
                enabled = [name == part for name in BODY]
                y = condition(self.z, self.code, self.params, enabled)
                block = slice((i + 1) * WIDTH, (i + 2) * WIDTH)
                changed = (y != self.z).any(dim=-1)
                expected = torch.zeros_like(changed)
                expected[:, block] = True
                self.assertTrue(torch.equal(changed, expected))
                x = self.z[:, block]
                centered = x - x.mean(-1, keepdim=True)
                torch.testing.assert_close(y[:, block], x + torch.expm1(torch.tensor(.45)) * centered - .3)

    def test_batched_swaps_agree_with_individual_recording_calls(self):
        codes = torch.stack([self.code, -self.code, torch.zeros_like(self.code)])
        batched = condition(self.z, codes, self.params)
        individual = torch.cat([condition(self.z, e, self.params) for e in codes])
        torch.testing.assert_close(batched, individual)
        self.assertTrue(torch.equal(batched[:, :WIDTH], self.z[:, :WIDTH].expand(3, -1, -1)))

    def test_invalid_mask_and_nonfinite_vector_are_rejected(self):
        with self.assertRaises(ValueError):
            condition(self.z, self.code, self.params, [True] * (len(BODY) - 1))
        with self.assertRaises(ValueError):
            condition(self.z, torch.full_like(self.code, float("nan")), self.params)

    def test_training_and_inference_affine_and_filter_agree(self):
        model = LocalAffine()
        model.load_state_dict(self.params)
        z = self.z + torch.linspace(-.3, .8, self.z.shape[1])[None,:,None]
        training = model(z[:,None],z[:,WIDTH:].mean(-1),self.code[None])[0][:,0]
        torch.testing.assert_close(training,condition(z,self.code,self.params))
        rng = np.random.default_rng(512)
        poses = rng.normal(size=(76,96)).astype(np.float32)
        scores = rng.normal(size=76).astype(np.float32)
        cfg = dict(threshold=.25,alpha=.7,gain=1.6)
        y = response_matrix(scores[None,None],cfg)[0,0] @ poses
        mean = y.mean(0)
        actual = apply_filter(poses,scores,cfg).reshape(76,-1)
        np.testing.assert_allclose(actual,mean+1.6*(y-mean),atol=2e-6)

    def test_round_trip_upper_and_full_body_on_the_same_rig(self):
        from limb_training.speech_pairs import JOINTS
        pose = np.broadcast_to([1.,0.,0.,0.,1.,0.],(3,75,6)).copy()
        pose[1,9,1] = .1
        pose[2,69,2] = -.2
        with TemporaryDirectory() as folder:
            root = Path(folder)
            save_bvh(pose[:,JOINTS],root/"upper.bvh")
            save_bvh(pose[:,1:],root/"full.bvh",list(range(1,75)))
            with self.assertRaises(ValueError):
                save_bvh(pose,root/"root.bvh",list(range(75)))
