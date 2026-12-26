import tempfile
import unittest
import struct
from pathlib import Path
from preprocessing.skeleton import read_bvh_header, body_parts
from preprocessing.create_splits import split_records
from preprocessing.audio import read_wav_header


class SkeletonTests(unittest.TestCase):
    def test_end_site_is_not_a_joint_and_channels_keep_their_order(self):
        text = '''HIERARCHY
ROOT Hips { OFFSET 0 0 0 CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
JOINT LeftArm { OFFSET 1 0 0 CHANNELS 3 Zrotation Yrotation Xrotation End Site { OFFSET 2 0 0 } }
JOINT RightArm { OFFSET -1 0 0 CHANNELS 3 Xrotation Yrotation Zrotation }
JOINT LeftUpLeg { OFFSET 0 -1 0 CHANNELS 3 Xrotation Yrotation Zrotation }
JOINT RightUpLeg { OFFSET 0 -1 0 CHANNELS 3 Xrotation Yrotation Zrotation }
JOINT Spine3 { OFFSET 0 1 0 CHANNELS 3 Xrotation Yrotation Zrotation } }
MOTION
Frames: 2.0
Frame Time: 0.02
'''
        cache = Path.cwd() / ".cache"
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            path = Path(directory) / "sample.bvh"
            path.write_text(text)
            header = read_bvh_header(path)
        skeleton = header["skeleton"]
        self.assertEqual(header["fps"], 50)
        self.assertEqual(len(skeleton["joints"]), 6)
        self.assertEqual([j["parent"] for j in skeleton["joints"]], [-1, 0, 0, 0, 0, 0])
        self.assertEqual(skeleton["joints"][1]["end_sites"], [[2, 0, 0]])
        self.assertEqual(skeleton["joints"][2]["channel_start"], 9)
        self.assertEqual(skeleton["joints"][0]["channels"][-3:], ["Zrotation", "Yrotation", "Xrotation"])
        parts = body_parts(skeleton)["parts"]
        outputs = [index for part in parts.values() for index in part["output_indices"]]
        self.assertEqual(sorted(outputs), list(range(6)))
        self.assertEqual(parts["left_arm"]["context_indices"], [5])


class SplitTests(unittest.TestCase):
    def records(self):
        rows = [{"dataset": "BEAT", "speaker_id": str(i), "source_group": f"BEAT:{i}",
                 "variant_id": str(i)} for i in range(10)]
        for i in range(6):
            for mirror in (False, True):
                rows.append({"dataset": "ZEGGS", "speaker_id": "actor", "style": "Happy",
                             "source_group": f"ZEGGS:{i}", "variant_id": f"{i}-{mirror}"})
        return rows

    def test_speakers_and_mirrored_recordings_do_not_leak(self):
        splits, _ = split_records(self.records())
        self.assertEqual(splits, split_records(self.records())[0])
        for left, right in (("beat_train", "beat_validation"), ("beat_train", "beat_test"), ("beat_validation", "beat_test")):
            self.assertFalse({r["speaker_id"] for r in splits[left]} & {r["speaker_id"] for r in splits[right]})
        self.assertFalse({r["source_group"] for r in splits["zeggs_development"]} & {r["source_group"] for r in splits["zeggs_test"]})
        self.assertEqual(sum(map(len, splits.values())), len(self.records()))
        self.assertTrue(all(r["dataset"] == "BEAT" for r in splits["beat_train"]))

    def test_overlapping_speakers_are_rejected(self):
        with self.assertRaises(ValueError):
            split_records(self.records(), validation_speakers=["1"], test_speakers=["1"])


class AudioTests(unittest.TestCase):
    def test_float_wav_metadata_and_truncated_data(self):
        cache = Path.cwd() / ".cache"
        cache.mkdir(exist_ok=True)
        fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
        data = struct.pack("<fff", 0.0, 0.1, -0.1)
        chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
        content = b"RIFF" + struct.pack("<I", len(chunks) + 4) + b"WAVE" + chunks
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            path = Path(directory) / "float.wav"
            path.write_bytes(content)
            header = read_wav_header(path)
            self.assertEqual(header["format"], "ieee_float")
            self.assertEqual(header["samples"], 3)
            self.assertEqual(header["duration_seconds"], 3 / 16000)
            path.write_bytes(content[:-1])
            with self.assertRaises(ValueError):
                read_wav_header(path)


if __name__ == "__main__":
    unittest.main()
