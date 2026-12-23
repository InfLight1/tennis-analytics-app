"""Report coverage and replay windows for incomplete point evidence."""
import unittest
import pandas as pd
import player_profile as profile
from test_rally_outcomes import ev


def report(rows, fps=30, **kwargs):
    events = pd.DataFrame(rows)
    events["shot_type"] = "serve"
    return profile.build_profiles(events, fps=fps, **kwargs)


class ReviewTests(unittest.TestCase):
    def test_ball_clearly_outside_the_sideline_does_not_become_a_net_error(self):
        result = report([ev(1, 12, "hit", "far", 2210, 300),
                         ev(1, 43, "hit", "near", 100, 30),
                         ev(1, 72, "bounce", None, 1120, -185, False)])
        self.assertEqual(result["review"]["called"][0]["ending"], "wide")

    def test_landing_back_on_hitters_half_is_not_an_unreturned_winner(self):
        for side, x, opponent, away in (("near", 350, "far", 1750), ("far", 1750, "near", 350)):
            with self.subTest(side=side):
                rows = [ev(1, 0, "hit", opponent, away, 200), ev(1, 40, "hit", side, x, 300)]
                own = report(rows + [ev(1, 68, "bounce", None, x, 300, True)])
                valid = report(rows + [ev(1, 68, "bounce", None, away, 300, True)])
                self.assertEqual(own["match"]["points_scored"], 0)
                self.assertEqual(valid["match"]["points_scored"], 1)
                self.assertEqual(valid["review"]["called"][0]["ending"], "winner")

    def test_pre_serve_bounces_do_not_shorten_time_between_attempts(self):
        result = report([ev(1, 30, "hit", "near", 0, 100), ev(1, 50, "net", None, 1188),
                         ev(2, 87, "bounce", None, 50, 250, True),
                         ev(2, 230, "hit", "near", 0, 100), ev(2, 250, "net", None, 1188)])
        self.assertEqual(result["coverage"]["first_serve_faults"], 1)
        self.assertEqual(result["players"]["player_1"]["stats"]["serve"]["double_faults"], 1)
        self.assertEqual(result["points"][1]["s"], 7.7)

    def test_unresolved_hitter_never_shows_a_winner_or_ending(self):
        result = report([ev(1, 30, "hit", "near", 100, 200),
                         ev(1, 70, "hit", "track_95", 2300, 200),
                         ev(1, 96, "bounce", None, -230, 200, False)])
        clip, = result["review"]["uncalled"]
        self.assertIsNone(clip["winner"])
        self.assertIsNone(clip["ending"])
        self.assertIsNone(result["points"][0]["winner"])
        self.assertEqual(result["match"]["points_scored"], 0)

    def test_extra_play_after_match_cannot_change_player_totals(self):
        rows = []
        for i in range(1, 50):
            rows.extend([ev(i, i*300, "hit", "near", 100, 200),
                         ev(i, i*300+25, "hit", "far", 2200, 200),
                         ev(i, i*300+45, "net", None, 1188)])
        result = report(rows, end_swaps={})
        self.assertEqual(result["match"]["points_scored"], 48)
        self.assertEqual(result["coverage"]["points_decided"], 48)
        self.assertEqual(result["players"]["player_1"]["stats"]["points_won"], 48)
        self.assertEqual(result["players"]["player_1"]["stats"]["serve"]["first_serves"], 48)
        self.assertEqual(result["coverage"]["after_match"], 1)
        self.assertFalse(result["review"]["uncalled"])

    def test_two_net_detections_cannot_cost_a_point_in_one_second(self):
        for fps in (30, 60):
            with self.subTest(fps=fps):
                rows = [ev(1, 20, "hit", "near", 0, 100), ev(1, 50, "net", None, 1188),
                        ev(2, 50+fps, "hit", "near", 0, 100), ev(2, 70+fps, "net", None, 1188)]
                result = report(rows, fps)
                self.assertEqual(result["match"]["points_scored"], 0)
                serve = result["players"]["player_1"]["stats"]["serve"]
                self.assertEqual(serve["first_serves"], 0)
                self.assertEqual(serve["double_faults"], 0)
                self.assertEqual(serve["second_serves"], 0)
                self.assertGreater(len(result["review"]["uncertain_serve"]), 0)

    def test_two_separate_faults_have_one_second_serve_and_one_lost_point(self):
        for fps in (30, 60):
            with self.subTest(fps=fps):
                gap = fps * 10
                result = report([ev(1, 20, "hit", "near", 0, 100), ev(1, 50, "net", None, 1188),
                                 ev(2, 50+gap, "hit", "near", 0, 100), ev(2, 70+gap, "net", None, 1188)], fps)
                serve = result["players"]["player_1"]["stats"]["serve"]
                self.assertEqual(result["match"]["points_scored"], 1)
                self.assertEqual(serve["first_serve_faults"], 1)
                self.assertEqual(serve["second_serves"], 1)
                self.assertEqual(serve["second_serves_in"], 0)
                self.assertEqual(serve["double_faults"], 1)

    def test_full_candidate_window_and_distinct_contacts(self):
        rows = pd.DataFrame([
            dict(rally_id=2, start_frame=305, end_frame=312),
            dict(rally_id=1, start_frame=10, end_frame=300),
        ])
        self.assertEqual(profile._review_clips(rows.sort_values("start_frame"), 30), [
            dict(rally_id=1, moment=10, clip=[0, 14]),
            dict(rally_id=2, moment=10.4, clip=[7.2, 14.4]),
        ])

    def test_no_hit_sequences_are_not_points(self):
        events = pd.DataFrame([
            dict(rally_id=1, frame=20, event_type="bounce", has_hit=False, player_side=None),
            dict(rally_id=2, frame=300, event_type="hit", has_hit=True, player_side="near"),
            dict(rally_id=3, frame=600, event_type="hit", has_hit=True, player_side="far"),
            dict(rally_id=3, frame=620, event_type="net", has_hit=True, player_side=None),
        ])
        events["table_x"], events["table_y"] = 100, 200
        events["shot_type"] = "serve"
        events["in_bounds"] = True
        result = profile.build_profiles(events, fps=30)
        c = result["coverage"]
        self.assertEqual(c["rallies_detected"], 3)
        self.assertEqual(c["possible_points"], 1)
        self.assertEqual(c["points_decided"], 0)
        self.assertEqual(c["rallies_undecided"], 1)
        self.assertEqual(result["review"]["uncalled"][0]["rally_id"], 2)
        self.assertEqual(result["review"]["uncertain_serve"][0]["rally_id"], 3)
        self.assertNotIn("review", profile.build_profiles(events))


if __name__ == "__main__":
    unittest.main()
