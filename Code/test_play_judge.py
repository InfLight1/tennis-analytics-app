"""What the look of the players says, and what the 3D step does with it."""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import ball_flight
import play_judge
import point_finder
from test_ball_flight import FPS, PARTNERS, court_matrix, phone, scene


def looks_of(people):
    """A made-up look for every player at every moment looked at."""
    p = people[[play_judge.is_moment(f, FPS) for f in people.frame]]
    return dict(frame=p.frame.to_numpy(), track_id=p.track_id.to_numpy(), looks=np.random.default_rng(0).normal(0, 1, (len(p), 128)).astype(np.float16))


class PlayJudge(unittest.TestCase):
    def test_looks_eight_times_a_second_at_any_frame_rate(self):
        for fps in (25, 29.97, 30):
            at = np.flatnonzero([play_judge.is_moment(f, fps) for f in range(int(fps * 20))])
            self.assertAlmostEqual(len(at) / 20, 8, delta=0.1)
            self.assertLessEqual(np.ptp(np.diff(at)), 1)

    def test_everybody_gets_the_place_they_stand_in(self):
        cam = phone()
        balls, people, _ = scene(cam, partners=PARTNERS)
        _, _, there, where = play_judge.inputs(looks_of(people), people, cam, FPS, balls, True)
        self.assertTrue(there[5:-5].all())
        # near left, near right, far left, far right
        np.testing.assert_allclose(np.median(where, 0), [(900, 200), (-20, 480), (2450, 190), (1750, 620)], atol=60)
        balls, people, _ = scene(cam)
        _, _, there, where = play_judge.inputs(looks_of(people), people, cam, FPS, balls, False)
        self.assertEqual(there.any(0).tolist(), [True, False, True, False])

    def test_only_looks_where_a_ball_is_about(self):
        cam = phone()
        balls, people, _ = scene(cam)
        late = pd.concat([people, people.assign(frame=people.frame + 3000)])
        frames = play_judge.inputs(looks_of(late), late, cam, FPS, balls, False)[0]
        self.assertLess(frames.max(), 3000)

    def test_what_was_judged_holds_for_a_moment_only(self):
        said = play_judge.per_frame(np.array([30, 34, 90]), np.array([2.0, 2.0, -2.0]),
                                    np.array([[1, np.nan, np.nan, np.nan]] * 3), FPS, 120)
        self.assertEqual(said[[32, 42, 60, 90, 110], 0].tolist(), [2, 2 - 4 * 8 / 56, 0, -2, 0])
        self.assertEqual(said[32].tolist(), [2, 1, 0])           # nobody seen at the far end says nothing about it

    def test_a_video_without_looks_or_with_nobody_in_it(self):
        cam = phone()
        balls, people, _ = scene(cam)
        self.assertIsNone(play_judge.evidence(None, people, cam, FPS, balls, False, 300))
        none = {k: v[:0] for k, v in looks_of(people).items()}
        self.assertIsNone(play_judge.evidence(none, people, cam, FPS, balls, False, 300))
        self.assertIsNone(play_judge.evidence(looks_of(people), people, cam, FPS, balls[:2], False, 300))

    def test_the_judges_answer_for_every_frame(self):
        cam = phone()
        balls, people, _ = scene(cam, partners=PARTNERS)
        said = play_judge.evidence(looks_of(people), people, cam, FPS, balls, True, 300)
        self.assertEqual(said.shape, (300, 3))
        self.assertTrue(np.isfinite(said).all())
        self.assertTrue((said[120:200] != 0).all())


class InTheEngine(unittest.TestCase):
    def events(self, said):
        """The made-up rally, with `said` (frame -> play, near hit, far hit) from the judges."""
        cam = phone()
        balls, people, times = scene(cam)
        with mock.patch.object(play_judge, "evidence", lambda *a: said and np.array([said(f, times) for f in range(400)], float)):
            return point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS), times

    def test_what_it_adds_to_each_flight(self):
        play = np.tile([1.0, -2.0, 9.0], (100, 1))                                    # play, no near hit, surely a far hit
        added = ball_flight._play_bonus(np.array([10, 40]), (np.array([0]), np.array([1])), FPS, play)[0]
        P, second = ball_flight.P, dict(zip(ball_flight.PAIRS, added))
        self.assertAlmostEqual(second[ball_flight.HN, ball_flight.BF], P["play_s"])
        self.assertAlmostEqual(second[ball_flight.BN, ball_flight.HN], P["play_s"] + P["play_event"] * (1 - 2))
        self.assertAlmostEqual(second[ball_flight.BF, ball_flight.HF], P["play_s"] + P["play_event"] * (1 + P["play_max"]))
        self.assertTrue(all(v == 0 for (a, b), v in second.items() if a in ball_flight.DEAD or b in ball_flight.DEAD))

    def test_a_rally_everybody_plays_stays_as_it_is(self):
        with_play, times = self.events(lambda f, times: (3 if f < times[-1] else -3, *(3 if min(abs(f - t) for t in hits) < 4 else -3
                                                                                      for hits in (times[[0, 4]], times[[2]]))))
        without = self.events(None)[0]
        self.assertEqual(with_play.event_type.tolist(), without.event_type.tolist())
        self.assertEqual(with_play.player_side.tolist(), without.player_side.tolist())
        self.assertLessEqual(np.abs(with_play.frame - times).max(), 4)


if __name__ == "__main__":
    unittest.main()
