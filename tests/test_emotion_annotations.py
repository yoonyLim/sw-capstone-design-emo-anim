from pathlib import Path
import tempfile
import unittest

from preprocessing.verify_emotion_annotations import filename_emotion, read_segments, verify_categories


class EmotionAnnotationTests(unittest.TestCase):
    def test_filename_categories_and_boundaries(self):
        for index, sequence in enumerate((64, 65, 73, 81, 87, 95, 103, 111)):
            self.assertEqual(filename_emotion(f"15_carlos_0_{sequence}_{sequence}"), index)
        self.assertEqual(filename_emotion("29_speaker_1_0_0"), 0)
        for invalid in ("15_carlos_0_64_65", "15_carlos_8_1_1", "15_carlos_0_119_119", "bad"):
            with self.assertRaises(ValueError):
                filename_emotion(invalid)

    def test_disagreement_is_quarantined_instead_of_overriding_either_source(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            verify_categories([{"emotion_id": 1}], filename_emotion("21_ayana_1_12_12"))

    def test_official_csv_category_id_and_full_timing_coverage(self):
        cache = Path(__file__).resolve().parents[1] / ".cache"
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            path = Path(directory) / "emotion.csv"
            path.write_text("06_fear,0.0,88,88,6\n")
            self.assertEqual(read_segments(path, 87.99648)[0]["emotion"], "fear")
            path.write_text("00_netural,0,88,88,0\n")
            self.assertEqual(read_segments(path, 88)[0]["emotion"], "neutral")
            for invalid in ("06_fear,0,88,88,5\n", "06_fear,1,88,87,6\n", "06_fear,0,89,89,6\n",
                            "06_fear,0,nan,nan,6\n", "06_fear,0,40,40,6\n06_fear,39,88,49,6\n"):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    read_segments(path, 88)


if __name__ == "__main__":
    unittest.main()
