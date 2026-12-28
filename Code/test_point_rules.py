import unittest

import pandas as pd

import point_rules
import rally_outcomes


def rally(rid, start, events, formation=-1, side="near", deuce=True, cut=False):
    """events: (kind, side, x, y, in) 30 frames apart."""
    return [dict(rally_id=rid, has_hit=True, event_type=k, frame=start + 30 * i, player_side=s, table_x=x, table_y=y,
                 in_bounds=ok, estimated=False, pos_source="measured", formation=formation,
                 formation_side=side if formation >= 0 else "", formation_deuce=deuce, cut_before=cut)
            for i, (k, s, x, y, ok) in enumerate(events)]


SERVE = ("hit", "near", 0.0, 550.0, None)
SERVE_AD = ("hit", "near", 0.0, 300.0, None)
SERVE_IN = ("bounce", "", 1600.0, 200.0, True)
SERVE_LONG = ("bounce", "", 2200.0, 200.0, False)
RETURN = ("hit", "far", 2400.0, 200.0, None)
RETURN_OUT = ("bounce", "", -200.0, 400.0, False)
RETURN_IN = ("bounce", "", 200.0, 400.0, True)


def decide(*rallies):
    out = rally_outcomes.rally_outcomes(pd.DataFrame(sum(rallies, [])), fps=30)
    return out.assign(winner=out.winner.astype(object).where(out.winner.notna(), None))


def last_touch(*events, doubles=False):
    """What is left of one rally once touches of a dead ball are gone."""
    left = point_rules.without_dead_touches(pd.DataFrame(rally(1, 100, events, 0)), doubles)
    return [(k, s) for k, s in zip(left.event_type, left.player_side)]


class DeadTouches(unittest.TestCase):
    NEAR_BACK, NEAR_VOLLEY = ("hit", "near", 0.0, 400.0, None), ("hit", "near", 900.0, 400.0, None)

    def test_a_ball_hit_back_after_it_landed_out_is_not_the_last_shot(self):
        play = [SERVE, SERVE_IN, RETURN, RETURN_OUT]
        self.assertEqual(last_touch(*play, self.NEAR_BACK), last_touch(*play))
        self.assertEqual(len(last_touch(SERVE, SERVE_IN, RETURN, RETURN_IN, self.NEAR_BACK)), 5)      # it was in: a real shot

    def test_a_ball_stopped_in_the_air_at_the_baseline_is_not_a_shot(self):
        play = [SERVE, SERVE_IN, RETURN]
        self.assertEqual(last_touch(*play, self.NEAR_BACK), last_touch(*play))
        self.assertEqual(len(last_touch(*play, self.NEAR_VOLLEY)), 4)                                 # a volley at the net is

    def test_a_shot_that_landed_is_kept(self):
        self.assertEqual(len(last_touch(SERVE, SERVE_IN, RETURN, RETURN_OUT, self.NEAR_BACK, SERVE_IN)), 6)

    def test_the_same_team_twice_in_a_row(self):
        play = [SERVE, SERVE_IN, RETURN]
        self.assertEqual(last_touch(*play, RETURN, RETURN_OUT, doubles=True), last_touch(*play))
        self.assertEqual(len(last_touch(*play, RETURN, RETURN_OUT)), 5)                               # singles: left alone

    def test_a_lone_serve_stays(self):
        self.assertEqual(last_touch(SERVE), [("hit", "near")])
        self.assertEqual(last_touch(SERVE, SERVE_LONG, RETURN), last_touch(SERVE, SERVE_LONG))        # a fault, hit back


class PointRules(unittest.TestCase):
    def test_fault_then_second_serve_is_one_point(self):
        out = decide(rally(1, 100, [SERVE, SERVE_LONG], 0), rally(2, 400, [SERVE, SERVE_IN, RETURN, RETURN_OUT], 1))
        self.assertEqual(out.reason[0], "first_serve_fault")
        self.assertEqual(out.winner.tolist()[1], "near")
        self.assertEqual(out.winner.notna().sum(), 1)

    def test_a_long_wait_after_a_serve_that_went_in_is_a_new_point(self):
        served = lambda landing, wait: decide(rally(1, 100, [SERVE, landing], 0),
                                              rally(2, 130 + wait * 30, [SERVE, SERVE_IN, RETURN, RETURN_OUT], 1)).point.tolist()
        self.assertEqual(served(SERVE_IN, 16), [0, 1])            # the side was misread: nobody waits this long to serve again
        self.assertEqual(served(SERVE_IN, 9), [0, 0])
        self.assertEqual(served(SERVE_LONG, 16), [0, 0])          # a fault that was seen: the ball had to be fetched

    def test_two_faults_lose_the_point(self):
        out = decide(rally(1, 100, [SERVE, SERVE_LONG], 0), rally(2, 400, [SERVE, SERVE_LONG], 1),
                     rally(3, 1300, [SERVE_AD, SERVE_IN], 2, deuce=False))
        self.assertEqual(out.winner.tolist(), [None, "far", "near"])
        self.assertTrue(out.serve_fault[1])

    def test_a_lone_missed_serve_is_not_called_a_double_fault(self):
        long = decide(rally(1, 100, [SERVE, SERVE_LONG], 0), rally(2, 1300, [SERVE_AD, SERVE_IN], 1, deuce=False))
        self.assertEqual((long.reason[0], long.winner[0], bool(long.serve_fault[0]), bool(long.unsure[0])),
                         ("not_seen", "far", False, True))
        net = decide(rally(1, 100, [SERVE, ("net", "", 1188.0, None, None)], 0),
                     rally(2, 1300, [SERVE_AD, SERVE_IN], 1, deuce=False))
        self.assertEqual((net.reason[0], net.winner[0], bool(net.serve_fault[0])), ("opponent_error", "far", True))

    def test_a_ball_knocked_back_after_the_point_changes_nothing(self):
        out = decide(rally(1, 100, [SERVE, SERVE_IN, RETURN, RETURN_OUT], 0),
                     rally(2, 280, [("hit", "near", 50.0, 300.0, None), ("bounce", "", 1500.0, 300.0, True)]))
        self.assertEqual(out.winner.tolist(), ["near", None])
        self.assertEqual(out.reason[1], "between_points")

    def test_nobody_serves_for_the_next_point_right_after_a_rally(self):
        """The players happened to stand as if to serve in the middle of a rally the tracker lost for a moment."""
        out = decide(rally(1, 100, [SERVE, SERVE_IN, RETURN, RETURN_IN], 0),
                     rally(2, 280, [SERVE_AD, SERVE_IN, RETURN, RETURN_OUT], 1, deuce=False))
        self.assertEqual(out.point.tolist(), [0, 0])
        self.assertEqual(out.winner.tolist(), [None, "near"])

    def test_new_side_is_a_new_point(self):
        out = decide(rally(1, 100, [SERVE, SERVE_IN], 0), rally(2, 500, [SERVE_AD, SERVE_IN], 1, deuce=False))
        self.assertEqual(out.winner.tolist(), ["near", "near"])
        self.assertEqual(out.point.tolist(), [0, 1])

    def test_lost_ball_in_one_rally_gives_one_winner(self):
        out = decide(rally(1, 100, [SERVE, SERVE_IN, RETURN, RETURN_IN], 0),
                     rally(2, 280, [("hit", "far", 2300.0, 300.0, None), RETURN_OUT]))
        self.assertEqual(out.reason[0], "continued")
        self.assertEqual(out.winner.tolist(), [None, "near"])

    def test_a_ball_lost_for_four_seconds_is_still_one_point(self):
        def found_again(gap):
            return decide(rally(1, 100, [SERVE, SERVE_IN, RETURN, RETURN_IN], 0),
                          rally(2, 190 + gap, [("hit", "far", 2300.0, 300.0, None), RETURN_OUT]))
        self.assertEqual(found_again(4 * 30).winner.tolist(), [None, "near"])
        self.assertEqual(found_again(7 * 30).point.tolist(), [0, 1])          # the players knock the ball about

    def test_a_second_serve_nobody_was_seen_lining_up_for(self):
        out = decide(rally(1, 100, [SERVE, SERVE_LONG], 0), rally(2, 130 + 9 * 30, [("hit", "near", 300.0, 200.0, None), SERVE_IN,
                                                                                    RETURN, RETURN_OUT]))
        self.assertEqual(out.point.tolist(), [0, 0])
        self.assertEqual(out.winner.tolist(), [None, "near"])

    def test_a_missed_serve_that_is_hit_back_before_a_cut_is_still_a_fault(self):
        out = decide(rally(1, 100, [SERVE, SERVE_LONG, RETURN], 0),
                     rally(2, 400, [SERVE_AD, SERVE_IN, RETURN, RETURN_OUT], 1, cut=True))
        self.assertEqual((out.reason[0], out.winner.tolist()), ("first_serve_fault", [None, "near"]))

    def test_an_ace_before_a_cut_is_a_point(self):
        out = decide(rally(1, 100, [SERVE, SERVE_IN], 0),
                     rally(2, 400, [("hit", "far", 2400.0, 200.0, None), RETURN_OUT], 1, cut=True))
        self.assertEqual(out.winner.tolist(), ["near", "near"])

    def test_a_short_end_of_a_long_rally_is_not_a_missed_serve(self):
        long = [SERVE, SERVE_IN, RETURN, RETURN_IN, ("hit", "near", 100.0, 400.0, None), ("bounce", "", 1700.0, 400.0, True)]
        out = decide(rally(1, 100, long, 0), rally(2, 340, [("hit", "far", 2300.0, 300.0, None), RETURN_OUT]),
                     rally(3, 800, [SERVE_AD, SERVE_IN], 1, cut=True))
        self.assertEqual(out.point.tolist(), [0, 0, 1])

    def test_cut_starts_a_new_point(self):
        out = decide(rally(1, 100, [SERVE, SERVE_IN, RETURN, RETURN_IN], 0),
                     rally(2, 280, [("hit", "far", 2300.0, 300.0, None), RETURN_OUT], cut=True))
        self.assertEqual(out.winner.tolist(), ["far", "near"])

    def test_last_shot_never_seen_landing_is_a_miss(self):
        out = decide(rally(1, 100, [SERVE, SERVE_IN, RETURN], 0))
        self.assertEqual((out.winner[0], out.reason[0]), ("near", "opponent_error"))
        self.assertFalse(out.serve_fault[0])

    def test_a_shot_that_comes_down_on_the_hitters_own_side_is_a_net_error(self):
        for landing, kind in (((1700.0, 400.0), "net"), ((200.0, -300.0), "wide")):
            out = decide(rally(1, 100, [SERVE, SERVE_IN, RETURN, ("bounce", "", *landing, landing[1] > 0)], 0))
            self.assertEqual((out.winner[0], out.reason[0], out.error_type[0]), ("near", "opponent_error", kind))

    def test_a_ball_knocked_back_between_points_scores_nothing(self):
        stray = ("hit", "far", 2400.0, 200.0, None)
        self.assertEqual(decide(rally(1, 100, [stray])).winner.tolist(), [None])

    def test_a_missed_return_is_not_a_double_fault(self):
        out = decide(rally(1, 100, [("hit", "far", 2400.0, 200.0, None)], formation=0, side="near"))
        self.assertEqual((out.winner[0], out.server[0], bool(out.serve_fault[0])), ("near", "near", False))

    def test_a_landing_nobody_saw_is_marked_unsure(self):
        seen = rally(1, 100, [SERVE, SERVE_IN, RETURN, RETURN_OUT], formation=0)
        unseen = rally(2, 1100, [SERVE_AD, SERVE_IN, RETURN, ("bounce", "", 400.0, 400.0, None)], formation=1, deuce=False)
        unseen[-1]["pos_source"] = "fitted"
        out = decide(seen, unseen)
        self.assertEqual(out.winner.tolist(), ["near", "near"])
        self.assertEqual(out.unsure.tolist(), [False, True])

    def test_a_landing_that_could_be_anywhere_is_marked_unsure(self):
        def landing(sigma):
            ev = pd.DataFrame(rally(1, 100, [SERVE, SERVE_IN, RETURN, RETURN_OUT], 0))
            ev["sigma_x"] = ev["sigma_y"] = [None, 20.0, None, sigma]
            return rally_outcomes.rally_outcomes(ev, fps=30).unsure.tolist()
        self.assertEqual((landing(60.0), landing(900.0)), ([False], [True]))

    def test_a_ball_hardly_seen_after_the_last_hit_is_marked_unsure(self):
        ends = [rally(1, 100, [SERVE, SERVE_IN, RETURN, RETURN_OUT], 0), rally(2, 1100, [SERVE, SERVE_IN, RETURN, RETURN_OUT], 1, deuce=False)]
        for share, rows in zip((0.9, 0.2), ends):
            [r.update(ball_seen=share) for r in rows]
        self.assertEqual(decide(*ends).unsure.tolist(), [False, True])

    def test_formation_names_the_server(self):
        out = decide(rally(1, 100, [RETURN, RETURN_OUT], 0, side="near"))
        self.assertEqual(out.server[0], "near")

    def test_events_without_formations_keep_the_old_rules(self):
        ev = pd.DataFrame(rally(1, 100, [SERVE, SERVE_IN])).drop(columns=["formation", "formation_side", "formation_deuce", "cut_before"])
        self.assertNotIn("point", rally_outcomes.rally_outcomes(ev, fps=30))


if __name__ == "__main__":
    unittest.main()
