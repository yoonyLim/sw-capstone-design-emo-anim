import unittest

import torch

from limb_training.sadness_data import activity_candidate_indices, choose_clips, coverage_weights


class SadnessCoverageTests(unittest.TestCase):
    def test_many_takes_do_not_give_a_speaker_or_script_extra_weight(self):
        groups = [("sadness", "A", 1)] * 10 + [("sadness", "A", 2), ("sadness", "B", 1), ("neutral", "B", 3)]
        rows = [{"emotion": label, "speaker_id": speaker, "prompt_start": prompt, "prompt_end": prompt}
                for label, speaker, prompt in groups]
        weights = coverage_weights(rows, ("neutral", "sadness"))
        torch.testing.assert_close(weights[:10].sum(), weights[10])
        torch.testing.assert_close(weights[:11].sum(), weights[11])
        torch.testing.assert_close(weights[:-1].sum(), weights[-1])

    def test_clip_draw_covers_all_time_regions_and_movement_ranks(self):
        activity = torch.rand((5, 27), generator=torch.Generator().manual_seed(5))
        ordered = activity_candidate_indices(activity, 9, 3)
        clips = choose_clips(torch.arange(27).expand(5, -1), ordered, torch.Generator().manual_seed(8))
        torch.testing.assert_close(clips // 3, torch.arange(9).expand(5, -1))
        ranks = ordered.eq(clips.unsqueeze(-1)).long().argmax(dim=2)
        for row in ranks:
            torch.testing.assert_close(row.bincount(minlength=3), torch.tensor([3, 3, 3]))


if __name__ == "__main__":
    unittest.main()
