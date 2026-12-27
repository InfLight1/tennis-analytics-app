"""Report coverage and replay windows for incomplete point evidence."""
import unittest
from unittest.mock import patch
import pandas as pd
import player_profile as profile
import point_review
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

    def test_a_point_lost_on_the_return_is_its_own_fix(self):
        rows = []
        for i in range(1, 7):       # three returns into the net, a serve never touched twice, and a miss later in a rally
            start = i * 600
            rows.append(ev(i, start, "hit", "near", 0, 100))
            if i <= 3:
                rows += [ev(i, start + 30, "hit", "far", 2300, 200), ev(i, start + 50, "net", None, 1188)]
            elif i <= 5:
                rows.append(ev(i, start + 20, "bounce", None, 1600, 300, True))
            else:
                rows += [ev(i, start + 30, "hit", "far", 2300, 200), ev(i, start + 60, "hit", "near", 100, 200),
                         ev(i, start + 90, "hit", "far", 2300, 200), ev(i, start + 110, "net", None, 1188)]
        receiver = report(rows, end_swaps={})["players"]["player_2"]
        lost = receiver["stats"]["lost_by"]
        self.assertEqual((lost["missed_returns"], lost["own_errors"], lost["opponent_winners"]), (5, {"net": 1}, 0))
        self.assertEqual(sum([lost["missed_returns"], *lost["own_errors"].values()]), receiver["stats"]["points_lost"])
        top = receiver["weaknesses"][0]
        self.assertEqual((top["id"], top["points"], top["chances"], len(top["moments"])), ("missed_returns", 5, 6, 5))
        self.assertEqual({w["id"]: w["out_of"] for w in receiver["weaknesses"] if w["tier"] == "headline"},
                         {"missed_returns": "return points", "errors_net": "points lost"})

    def test_a_point_whose_rally_was_not_seen_counts_but_blames_nothing(self):
        rows = [dict(e, formation=0, formation_side="near", formation_deuce=True, cut_before=False, pos_source="measured") for e in
                (ev(1, 100, "hit", "near", 0, 550), ev(1, 130, "bounce", None, 2200, 200, False))]
        result = report(rows, end_swaps={})
        lost, won = (result["players"][p]["stats"] for p in ("player_1", "player_2"))
        self.assertEqual((lost["points_lost"], lost["lost_by"]["unseen"], lost["lost_by"]["double_faults"]), (1, 1, 0))
        self.assertEqual((won["won_by"]["unseen"], won["avg_rally_shots"], won["rally_length"]["short"]["played"]), (1, None, 0))
        self.assertEqual(result["review"]["unsure"][0]["ending"], "not_seen")
        decision = dict(server="player_1", winner="player_1", ending="not_seen")
        fixed = point_review.project(result, {"1": decision})["players"]["player_1"]["stats"]
        self.assertEqual((fixed["points_won"], fixed["won_by"]["unseen"], fixed["won_by"]["aces"]), (1, 1, 0))

    def test_a_beaten_player_learns_why_when_the_tracking_shows_it(self):
        def rally(i, x, land_y):    # serve, return, then the near player's shot from x that lands in and never comes back
            t = i * 600
            return [ev(i, t, "hit", "near", 0, 300), ev(i, t + 30, "hit", "far", 2300, 200),
                    ev(i, t + 60, "hit", "near", x, 400), ev(i, t + 90, "bounce", None, 1900, land_y, True)]
        rows = rally(1, 700, 300) + rally(2, 60, 750) + rally(3, 60, 250)
        lost = report(rows, end_swaps={})["players"]["player_2"]["stats"]["lost_by"]
        self.assertEqual((lost["opponent_winners"], lost["beaten_by"]), (3, {"opponent_at_net": 1, "out_of_position": 1}))
        with patch.object(profile.config, "MATCH_TYPE", "doubles"):      # the partner covers the far ball
            lost = report(rows, end_swaps={})["players"]["player_2"]["stats"]["lost_by"]
        self.assertEqual(lost["beaten_by"], {"opponent_at_net": 1, "out_of_position": 0})

    def test_unresolved_hitter_never_shows_a_winner_or_ending(self):
        result = report([ev(1, 30, "hit", "near", 100, 200),
                         ev(1, 70, "hit", "track_95", 2300, 200),
                         ev(1, 96, "bounce", None, -230, 200, False)])
        clip, = result["review"]["uncalled"]
        self.assertIsNone(clip["winner"])
        self.assertIsNone(clip["ending"])
        self.assertIsNone(result["points"][0]["winner"])
        self.assertEqual(result["match"]["points_scored"], 0)

    def test_a_long_one_sided_match_counts_every_point(self):
        """Two sets of 6-0 are 48 points: the app does not guess that the match is over then."""
        rows = []
        for i in range(1, 50):
            rows.extend([ev(i, i*300, "hit", "near", 100, 200),
                         ev(i, i*300+25, "hit", "far", 2200, 200),
                         ev(i, i*300+45, "net", None, 1188)])
        result = report(rows, end_swaps={})
        self.assertEqual(result["match"]["points_scored"], 49)
        self.assertEqual(result["coverage"]["points_decided"], 49)
        self.assertEqual(result["players"]["player_1"]["stats"]["points_won"], 49)
        self.assertEqual(result["players"]["player_1"]["stats"]["serve"]["first_serves"], 49)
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

    def test_what_nobody_can_practise_is_never_the_first_fix(self):
        s = {"points_lost": 20, "points_won": 0, "won_by": {"winners": 0, "aces": 0, "opponent_errors": 0},
             "lost_by": {"own_errors": {"unclassified": 8, "net": 3}, "missed_returns": 0, "opponent_winners": 9,
                         "beaten_by": {"opponent_at_net": 2}},
             "serve": {"double_faults": 0, "first_serves": 0, "points_served": 0}, "return": {"return_points": 0},
             "rally_length": {b: {"played": 0, "won": 0} for b in ("short", "long")}}
        self.assertEqual([p["id"] for p in profile._patterns(s)[0]],
                         ["errors_net", "opponent_at_net", "errors_unclassified", "opponent_winners"])


if __name__ == "__main__":
    unittest.main()
