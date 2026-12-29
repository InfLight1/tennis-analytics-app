"""How likely each call is right, before the score is followed. Run: python test_call_certainty.py"""
import unittest

import numpy as np
import pandas as pd

import call_certainty
import score_reader
from test_score_reader import match, seen

FPS = 30
RALLY = [(0, "hit", "near", 0.0, 600.0), (20, "bounce", "", 1700.0, 300.0), (45, "hit", "far", 2400.0, 250.0),
         (70, "bounce", "", 700.0, 500.0), (90, "hit", "near", 100.0, 520.0)]
IN_THE_NET = (105, "net", "", 1189.0, 500.0, 5.0)
NEAR_THE_LINE = (125, "bounce", "", 2370.0, 800.0, 90.0)
WELL_OUT = (125, "bounce", "", 2900.0, 500.0, 15.0)


def rally(last, reason, rally_id=0):
    rows = [dict(rally_id=rally_id, frame=f, event_type=e, player_side=s, table_x=x, table_y=y, sigma_x=c, sigma_y=c, ball_seen=0.8,
                 formation=0) for f, e, s, x, y, c in [(*r, 10.0) for r in RALLY] + [last]]
    out = dict(rally_id=rally_id, server="near", winner="near" if reason == "opponent_no_return" else "far", reason=reason, unsure=False)
    return pd.DataFrame(rows), pd.DataFrame([out])


class Certainty(unittest.TestCase):
    def chance(self, last, reason):
        return call_certainty.add(*rally(last, reason), FPS).certainty[0]

    def test_a_ball_in_the_net_is_surer_than_one_that_lands_near_a_line(self):
        net, line = self.chance(IN_THE_NET, "opponent_error"), self.chance(NEAR_THE_LINE, "opponent_no_return")
        self.assertGreater(net, line + 0.1)
        self.assertGreater(self.chance(WELL_OUT, "opponent_error"), line)

    def test_every_chance_is_a_share(self):
        for last in (IN_THE_NET, NEAR_THE_LINE, WELL_OUT):
            for reason in ("opponent_error", "opponent_no_return"):
                self.assertTrue(0 < self.chance(last, reason) < 1)

    def test_nobody_won_and_missing_numbers(self):
        events, out = rally(WELL_OUT, "opponent_error")
        self.assertTrue(np.isnan(call_certainty.add(events, out.assign(winner=None), FPS).certainty[0]))
        blind = events.drop(columns=["sigma_x", "sigma_y", "ball_seen"]).assign(table_x=np.nan)
        self.assertTrue(0 < call_certainty.add(blind, out, FPS).certainty[0] < 1)
        only_a_bounce = events[events.event_type == "bounce"].tail(1)
        self.assertTrue(0 < call_certainty.add(only_a_bounce, out, FPS).certainty[0] < 1)

    def test_the_score_overrules_a_shaky_call_before_a_certain_one(self):
        """One point of a perfect reading is wrong: called for the player who did not win it."""
        points = match()
        wrong = next(k for k in range(8, 20) if points[k]["near_won"] == points[k]["near_serves"])
        out = seen([dict(p, near_won=p["near_won"] != (k == wrong)) for k, p in enumerate(points)])
        chance = {c: score_reader.correct(out.assign(certainty=np.where(out.index == wrong, c, 0.95))) for c in (0.55, 0.97)}
        right = "near" if points[wrong]["near_won"] else "far"
        self.assertEqual(chance[0.55].winner[wrong], right)
        shaky, certain = ((f.chance[wrong] if f.winner[wrong] == right else 1 - f.chance[wrong]) for f in (chance[0.55], chance[0.97]))
        self.assertGreater(shaky, certain)


if __name__ == "__main__":
    unittest.main()
