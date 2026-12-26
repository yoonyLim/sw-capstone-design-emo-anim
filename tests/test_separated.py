"""Mechanics of the modular speech model, independent of training files."""
import unittest
import numpy as np
import torch

from limb_training.separated import hold, intensity, amplify, synthesize
from limb_training.train_separated import center_by_speaker, positions, traces
from limb_training.emotion_motion_eval import _wrists
from limb_training.speech_metrics import _activity


class TestSeparated(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(31)
        self.base = self.rng.normal(size=(27,96)).astype(np.float32)
        self.logits = self.rng.normal(size=27).astype(np.float32)
        self.w = self.rng.normal(size=64).astype(np.float32)
        self.opts = dict(weights=self.w, alpha=.7, threshold=.25, gain=1.6)

    def test_direction_reversal_uses_the_same_intervals(self):
        before = hold(self.base, self.logits, .25, .7)
        rev = np.r_[self.logits[0], self.logits[1:][::-1]]
        after = hold(self.base[::-1], rev, .25, .7)
        np.testing.assert_allclose(before, after[::-1], atol=1e-6)

    def test_speech_gate_and_short_sequences(self):
        opened = hold(self.base, np.full(27,20.), .25, 1.)
        closed = hold(self.base, np.full(27,-20.), .25, 1.)
        np.testing.assert_allclose(opened, self.base, atol=1e-6)
        self.assertLess(np.std(np.diff(closed,axis=0)), .05*np.std(np.diff(opened,axis=0)))
        for n in (1,2,27):
            stationary = np.tile(self.base[0],(n,1))
            y = synthesize(stationary,self.logits[:n],self.w,self.opts)
            np.testing.assert_allclose(y.reshape(n,96), stationary, atol=1e-6)
        with self.assertRaises(ValueError):
            hold(self.base, self.logits[:-1], .25, .7)

    def test_scalar_emotion_gain_does_not_retime_6d_signal(self):
        np.testing.assert_allclose(intensity(self.w, -self.w), np.exp(-.35))
        np.testing.assert_allclose(intensity(self.w, self.w), np.exp(.35))
        self.assertEqual(intensity(self.w, np.zeros(64)), 1.)
        x = amplify(self.base, self.w, self.opts)
        y = amplify(self.base, -self.w, self.opts)
        np.testing.assert_allclose(x.mean(0), y.mean(0), atol=1e-6)
        np.testing.assert_allclose(np.diff(x,axis=0), np.exp(.7)*np.diff(y,axis=0), atol=2e-6)

    def test_centering_removes_speaker_offsets(self):
        ids = np.array(["a","b","b","a"])
        x = np.arange(20).reshape(4,5)
        centered = center_by_speaker(x,ids)
        np.testing.assert_allclose(center_by_speaker(x + (ids=="b")[:,None]*11,ids), centered)
        for speaker in np.unique(ids):
            np.testing.assert_allclose(centered[ids==speaker].mean(0), 0)

    def test_selection_and_final_evaluation_use_the_same_rig(self):
        gt = _wrists(self.base, len(self.base))
        predicted = positions(self.base, torch.device("cpu")).transpose(0,2,1)
        np.testing.assert_allclose(gt, predicted, atol=2e-6)
        speed, _ = traces(predicted.transpose(0,2,1), [12,15])
        self.assertEqual(list(map(len,speed)), [11,14])
        self.assertAlmostEqual(_activity(np.stack([gt[:12],gt[:12]],1))["speed_m_s"],
                               speed[0].mean(), places=4)
