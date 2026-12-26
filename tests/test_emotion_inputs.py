"""Regression tests for label alignment and label-independent audio conditions."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile
import torch

from limb_training.config import file_hash
from limb_training.emotion_inputs import _match, encode_wav, pooled_hidden, standardize_hidden
from limb_training.train_audio_condition import (
    CLIPS_PER_RECORDING, CLIP_SAMPLES, EMOTIONS, FEATURE_RECIPE, RATE, features, model_for,
)


class EmotionInputsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(recording_id="b", speaker_id="2", intervals=[(0, 10)], emotion_id=1),
            dict(recording_id="a", speaker_id="1", intervals=[(.05, 9.99)], emotion_id=3),
        ]
        self.archive = (np.array(["a", "unused", "b"]), np.array(["1", "9", "2"]),
                        np.array([150, 200, 140]))

    def test_join_id_order_and_annotation_boundaries(self):
        aligned = _match(self.rows, *self.archive)
        np.testing.assert_array_equal(aligned["indices"], [0, 2])
        np.testing.assert_array_equal(aligned["starts"], [1, 0])
        np.testing.assert_array_equal(aligned["stops"], [149, 140])
        np.testing.assert_array_equal(aligned["oracle"].argmax(-1), [3, 1])

    def test_broken_join_fails_closed(self):
        for patch in ({"recording_id": "a"}, {"recording_id": "missing"},
                      {"speaker_id": "bad"}, {"intervals": [(0, 1), (3, 4)]},
                      {"intervals": [(20, 30)]}, {"emotion_id": -1}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                _match([{**self.rows[0], **patch}, self.rows[1]], *self.archive)

    def test_hidden_features_before_final_classifier(self):
        model = model_for(4)
        vectors = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
        payload = dict(mean=torch.zeros(4), scale=torch.ones(4))
        hidden = pooled_hidden(vectors, model, payload)
        self.assertEqual(hidden.shape, (2, 64))
        with torch.no_grad():
            model[-1].weight.zero_()
            expected = model[:5](vectors.clamp(-8, 8)).mean(1).numpy()
        np.testing.assert_allclose(hidden, expected)
        np.testing.assert_allclose(hidden, pooled_hidden(vectors, model, payload))

    def test_no_held_out_fitting(self):
        x = np.array([[4, 9], [100, -999]], dtype=np.float32)
        mean, scale = np.array([2, 5]), np.array([1, 2])
        norm = standardize_hidden(x, mean, scale)
        np.testing.assert_array_equal(norm[0], [2, 2])
        np.testing.assert_array_equal(norm[:1], standardize_hidden(x[:1], mean, scale))
        with self.assertRaises(ValueError):
            standardize_hidden(x, mean, np.zeros(2))

    def test_audio_only_inference_needs_no_labels_or_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "clip.wav"
            checkpoint = root / "classifier.pt"
            wavfile.write(wav, 8000, np.zeros((8000, 2), dtype=np.int16))
            count = len(features(np.zeros(CLIP_SAMPLES, dtype=np.float32)))
            model = model_for(count)
            torch.save(dict(
                format_version=1, class_order=list(EMOTIONS), feature_recipe=FEATURE_RECIPE,
                sample_rate=RATE, clip_samples=CLIP_SAMPLES, clips_per_recording=CLIPS_PER_RECORDING,
                feature_count=count, mean=torch.zeros(count), scale=torch.ones(count),
                model_state=model.state_dict()), checkpoint)
            np.savez(root / "train.npz", mean=np.zeros(64), scale=np.ones(64),
                     checkpoint=file_hash(checkpoint))
            vector = encode_wav(wav, root, checkpoint)
            self.assertEqual(vector.shape, (64,))
            self.assertTrue(np.isfinite(vector).all())
            self.assertEqual(vector.dtype, np.float32)
            np.testing.assert_array_equal(vector, encode_wav(wav, root, checkpoint))


if __name__ == "__main__":
    unittest.main()
