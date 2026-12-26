import json
import unittest

import numpy as np
import torch
from torch import nn

from limb_training.config import PROJECT_ROOT
from limb_training.evaluate_activity import active_labels, classify, add_counts
from limb_training.speech_metrics import _rig
from limb_training.train_activity_speech import ActivitySpeech, labels, losses, target_speed
from limb_training.train_latent_speech import LatentSpeech


class ActivityTests(unittest.TestCase):
    def test_labels_use_matching_fk_without_cross_recording_jump(self):
        torch.manual_seed(42)
        a = torch.randn(19, 96)
        b = torch.randn(17, 96)
        b[:] = b[0].clone()
        bones = _rig()[1].float()
        data = dict(lengths=np.array([len(a), len(b)]), motion=torch.cat([a, b]).numpy())
        values, fraction = labels(data, bones, "cpu")
        torch.testing.assert_close(values[1:len(a)], target_speed(a[None], bones)[0])
        self.assertTrue((values[len(a):] == 0).all())
        actual = active_labels(data["motion"].reshape(-1, 16, 6), data["lengths"])
        self.assertAlmostEqual(fraction, np.concatenate(actual).mean(), 6)

    def test_both_heads_train_with_frozen_latent_and_no_motion_input(self):
        parts = json.loads((PROJECT_ROOT / "assets/skeletons/body_parts.json").read_text())["parts"]
        latent = LatentSpeech(parts, torch.zeros(192), torch.ones(192), torch.zeros(96), torch.ones(96))
        net = ActivitySpeech(latent)
        x = torch.randn(2, 12, 65)
        pred = net(x)
        self.assertEqual(pred.shape, (2, 96, 65))
        self.assertTrue(torch.isfinite(pred).all())
        loss = losses(net.head(x), torch.rand(2, 65), torch.tensor(.2))
        loss.backward()
        self.assertTrue((net.head[-1].weight.grad.abs().sum(dim=(1, 2)) > 0).all())
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in latent.parameters()))

    def test_activity_and_intensity_control_the_latent_amplitude(self):
        class Decoder(nn.Module):
            def decode(self, z):
                return z
        net = ActivitySpeech(Decoder())
        z, control = torch.ones(1, 192, 64), torch.zeros(1, 2, 64)
        off, on = control.clone(), control.clone()
        off[:, 0] = -3
        on[:, 0] = 3
        active = net.decode(z, on)
        self.assertLess(net.decode(z, off).max().item(), 1e-4)
        self.assertGreater(active.min().item(), .8)
        on[:, 1] = 1
        self.assertTrue((net.decode(z, on) > active).all())

    def test_pause_confusion_and_undefined_precision(self):
        self.assertIsNone(classify(dict(tp=10, tn=0, fp=2, fn=0))["pause_precision"])
        result = dict(summary={}, by_speaker={}, per_recording=[
            dict(frames=6, active_fraction=.4, true_active_fraction=.6, speed_ratio=1.)])
        add_counts(result, [np.array([1, 0, 0, 1, 0], bool)], [np.array([1, 1, 1, 0, 0], bool)])
        metrics = result["summary"]["pooled"]
        self.assertEqual(metrics["counts"], dict(tp=1, tn=1, fp=1, fn=2))
        self.assertAlmostEqual(metrics["pause_f1"], .4)
