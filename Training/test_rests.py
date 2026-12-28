"""The breaks between points that the online matches cut out, put back for scoring. No private videos required."""
import unittest

import numpy as np
import pandas as pd

import score_with_pauses as scorer

FPS = 30


def lively(jumps, frames=9000):
    """A picture with players close to the camera (much of it changes all the time) that jumps at these frames."""
    step = np.random.default_rng(1).uniform(5, 18, frames)
    step[jumps] = 45
    return np.c_[step, np.maximum(step, 20)]


class Breaks(unittest.TestCase):
    ends = np.arange(600, 9000, 600)

    def test_a_missed_cut_is_added_where_the_board_changes(self):
        added = scorer.between_points(np.array([600]), lively(self.ends + 6), self.ends, FPS)
        self.assertEqual(list(added), [600] + list(self.ends[1:] + 6))

    def test_the_board_may_change_a_moment_after_the_cut(self):
        added = scorer.between_points(np.array([], int), lively(self.ends - 24), self.ends, FPS)
        self.assertEqual(list(added), list(self.ends - 24))

    def test_nothing_is_added_when_the_picture_runs_on_as_the_board_changes(self):
        for jumps in (self.ends + 300, np.array([], int)):
            self.assertEqual(list(scorer.between_points(np.array([50]), lively(jumps), self.ends, FPS)), [50])

    def test_players_rest_longer_after_a_point_than_before_a_second_serve(self):
        later = scorer.with_rests(1200, np.array([300, 600, 900]), pd.DataFrame({"time_s": [600 / FPS]}), FPS)
        gaps = np.diff(later)
        self.assertEqual(list(np.flatnonzero(gaps > 1)), [299, 599, 899])
        self.assertAlmostEqual(gaps[299], (scorer.BEFORE_SECOND_SERVE_S[0] - scorer.CLIP_ENDS_S) * FPS, delta=2)
        self.assertAlmostEqual(gaps[599], (scorer.AFTER_POINT_S[0] - scorer.CLIP_ENDS_S) * FPS, delta=2)
        self.assertAlmostEqual(gaps[899], (scorer.AFTER_POINT_S[1] - scorer.CLIP_ENDS_S) * FPS, delta=2)

    def test_players_sit_down_when_they_change_ends(self):
        truth = pd.DataFrame({"time_s": [300 / FPS, 600 / FPS, 900 / FPS]})
        gaps = np.diff(scorer.with_rests(1200, np.array([300, 600, 900]), truth, FPS, near=[1, 1, 0]))
        self.assertAlmostEqual(gaps[299], (scorer.AFTER_POINT_S[0] - scorer.CLIP_ENDS_S) * FPS, delta=2)
        self.assertAlmostEqual(gaps[599], (scorer.CHANGE_ENDS_S[0] - scorer.CLIP_ENDS_S) * FPS, delta=2)
        self.assertAlmostEqual(gaps[899], (scorer.AFTER_POINT_S[1] - scorer.CLIP_ENDS_S) * FPS, delta=2)


if __name__ == "__main__":
    unittest.main()
