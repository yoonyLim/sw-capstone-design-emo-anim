import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch
from preprocessing.motion import local_quaternions, resample, quaternion_to_6d, read_motion
from preprocessing.prepare_motion import compute_stats
from preprocessing.skeleton import read_bvh_header
from limb_training.config import file_hash
from limb_training.geometry import rotation_6d_to_matrix, forward_kinematics
from limb_training.models import LimbAutoencoder
from limb_training.losses import reconstruction_loss
from limb_training.dataset import CachedMotionDataset
from limb_training.export_reconstruction import write_bvh

ROOT = Path(__file__).resolve().parents[1]


def temporary():
    directory = ROOT / ".cache"
    directory.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=directory)


class RotationTests(unittest.TestCase):
    def test_declared_intrinsic_channel_order(self):
        skeleton = {"joints": [{"name": "Hips", "parent": -1, "channel_start": 0,
                    "channels": ["Xposition", "Yposition", "Zposition", "Xrotation", "Yrotation", "Zrotation"]}]}
        values = np.array([[10, 20, 30, 90, 90, 0]], dtype=np.float32)
        quaternions, translation = local_quaternions(skeleton, values)
        rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        np.testing.assert_allclose(Rotation.from_quat(quaternions[0, 0]).as_matrix(), rx @ ry, atol=1e-6)
        np.testing.assert_equal(translation, [[10, 20, 30]])

    def test_slerp_crosses_angle_wrap_on_shortest_path(self):
        quaternions = Rotation.from_euler("Z", [179, -179], degrees=True).as_quat()[:, None, :].astype(np.float32)
        root = np.array([[0, 0, 0], [2, 0, 0]], dtype=np.float32)
        result, translation = resample(quaternions, root, source_dt=1.0, target_fps=2)
        expected = Slerp([0, 1], Rotation.from_quat(quaternions[:, 0]))([0, 0.5, 1]).as_matrix()
        np.testing.assert_allclose(Rotation.from_quat(result[:, 0]).as_matrix(), expected, atol=1e-6)
        np.testing.assert_allclose(translation[1], [1, 0, 0])
        self.assertLess(expected[1, 0, 0], -0.99)

    def test_six_dimensions_recover_valid_rotation_even_for_zero_prediction(self):
        matrices = Rotation.random(12, random_state=5).as_matrix().astype(np.float32)
        six = torch.tensor(matrices[:, :2].reshape(-1, 6))
        torch.testing.assert_close(rotation_6d_to_matrix(six), torch.tensor(matrices), atol=1e-6, rtol=1e-6)
        output = rotation_6d_to_matrix(torch.zeros(2, 6))
        torch.testing.assert_close(output @ output.transpose(-1, -2), torch.eye(3).expand(2, 3, 3))
        torch.testing.assert_close(torch.linalg.det(output), torch.ones(2))

    def test_forward_kinematics_uses_parent_rotation_and_recording_offsets(self):
        rotations = torch.eye(3).repeat(1, 1, 2, 1, 1)
        rotations[0, 0, 0] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        positions = forward_kinematics(rotations, torch.tensor([[0., 0., 0.], [1., 0., 0.]]), [-1, 0], torch.tensor([[[2., 3., 0.]]]))
        torch.testing.assert_close(positions[0, 0, 1], torch.tensor([2., 4., 0.]))

    def test_bvh_export_preserves_root_and_channel_order(self):
        skeleton = json.loads((ROOT / "assets/skeletons/beat_skeleton.json").read_text())
        matrices = Rotation.from_euler("XYZ", [12, -20, 32], degrees=True).as_matrix()
        matrices = np.broadcast_to(matrices, (3, 75, 3, 3)).copy()
        root = np.array([[1, 2, 3], [1.1, 2, 3], [1.2, 2, 3]])
        with temporary() as directory:
            output = Path(directory) / "roundtrip.bvh"
            write_bvh(skeleton["source_bvh"], output, matrices, root, 60, 0.01)
            header, values = read_motion(output)
            quats, recovered_root = local_quaternions(header["skeleton"], values)
        np.testing.assert_allclose(Rotation.from_quat(quats.reshape(-1, 4)).as_matrix().reshape(3, 75, 3, 3), matrices, atol=1e-6)
        np.testing.assert_allclose(recovered_root * 0.01, root, atol=1e-6)


class DatasetTests(unittest.TestCase):
    def test_exact_window_and_training_only_statistics(self):
        with temporary() as directory:
            root = Path(directory)
            recording = root / "recording"
            recording.mkdir()
            features = np.ones((64, 2, 6), dtype=np.float32)
            np.save(recording / "rotations_6d.npy", features)
            np.save(recording / "root_translation.npy", np.zeros((64, 3), dtype=np.float32))
            np.save(recording / "root_velocity.npy", np.zeros((64, 3), dtype=np.float32))
            np.save(recording / "offsets.npy", np.zeros((2, 3), dtype=np.float32))
            (recording / "metadata.json").write_text(json.dumps({"recipe_id": "test", "frames": 64}))
            row = {"cache_directory": str(recording), "cache_frames": 64, "recipe_id": "test"}
            index = root / "beat_train.jsonl"
            index.write_text(json.dumps(row) + "\n")
            (root / "beat_train.report.json").write_text(json.dumps({"complete": True, "full_split": True,
                "prepared_records": 1, "index_sha256": file_hash(index)}))
            dataset = CachedMotionDataset(root, "beat_train", window=64, stride=64)
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["motion"].shape, (64, 2, 6))
            # Validation data exist but are deliberately absent from the fit list.
            (root / "validation").mkdir()
            np.save(root / "validation/rotations_6d.npy", features * 100)
            compute_stats([row], root, "training_hash")
            with np.load(root / "train_stats.npz") as stats:
                np.testing.assert_allclose(stats["rotations_6d_mean"], 1)
            report = json.loads((root / "train_stats.json").read_text())
            self.assertEqual(report["fit_split"], "beat_train")
            self.assertEqual(report["frames"], 64)
            dataset.close()


class ModelTests(unittest.TestCase):
    def test_accumulated_unequal_microbatches_match_full_batch_gradients(self):
        torch.set_num_threads(2)
        mapping = json.loads((ROOT / "assets/skeletons/body_parts.json").read_text())
        stats = {"rotations_6d_mean": np.zeros((75, 6)), "rotations_6d_std": np.ones((75, 6)),
                 "root_velocity_mean": np.zeros(3), "root_velocity_std": np.ones(3)}
        full = LimbAutoencoder(mapping, stats, width=8)
        accumulated = LimbAutoencoder(mapping, stats, width=8)
        accumulated.load_state_dict(full.state_dict())
        target = torch.tensor(Rotation.random(3 * 16 * 75, random_state=6).as_matrix()[:, :2].reshape(3, 16, 75, 6), dtype=torch.float32)
        root = torch.zeros(3, 16, 3)
        full(target, root).square().mean().backward()
        for section in (slice(0, 2), slice(2, 3)):
            batch = target[section]
            (accumulated(batch, root[section]).square().mean() * len(batch) / len(target)).backward()
        for left, right in zip(full.parameters(), accumulated.parameters()):
            torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=1e-4)

    def test_every_part_has_gradients_and_temporal_bottleneck(self):
        torch.set_num_threads(2)
        mapping = json.loads((ROOT / "assets/skeletons/body_parts.json").read_text())
        stats = {"rotations_6d_mean": np.zeros((75, 6)), "rotations_6d_std": np.ones((75, 6)),
                 "root_velocity_mean": np.zeros(3), "root_velocity_std": np.ones(3)}
        model = LimbAutoencoder(mapping, stats, width=8)
        target = torch.tensor(Rotation.random(2 * 64 * 75, random_state=4).as_matrix()[:, :2].reshape(2, 64, 75, 6), dtype=torch.float32)
        codes = []
        hook = model.encoders["left_arm"].register_forward_hook(lambda _, inputs, outputs: codes.append(outputs.shape))
        output = model(target, torch.zeros(2, 64, 3))
        hook.remove()
        self.assertEqual(codes[0][-1], 16)
        self.assertEqual(output.shape, target.shape)
        parents = [j["parent"] for j in json.loads((ROOT / "assets/skeletons/beat_skeleton.json").read_text())["joints"]]
        loss, _ = reconstruction_loss(output, target, torch.zeros(2, 75, 3), parents, mapping["parts"], 60,
                                       {"rotation": 1., "feature": .1, "position": 1., "velocity": .01})
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name in mapping["parts"]:
            gradients = [p.grad for p in model.encoders[name].parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients), name)
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0, name)


if __name__ == "__main__":
    unittest.main()
