"""Following the score to correct single misread points. Run: python test_score_reader.py"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import config
import score_reader

TIEBREAK_SERVES = [True, False, False, True, True, False, True, False, False, True, True, False]      # near end, 12 points
GAMES = "SSSS RSRRSR SSRSS SRSRSS RRSSRR SSSRS".split()      # S: the server wins the point, R: the returner


def match(games=GAMES):
    """What a perfect reading of these games gives, from the near player's first service game on."""
    out, near_serves, swapped = [], True, False
    for k, game in enumerate(games):
        for i, w in enumerate(game):
            out.append(dict(near_serves=near_serves, deuce=i % 2 == 0, swapped=swapped, near_won=near_serves == (w == "S"),
                            sure=score_reader.SURE))
        if k % 2 == 0:                       # an odd game is over: the players change ends, so the same end serves again
            swapped = not swapped
        else:
            near_serves = not near_serves
    return out


def match_with_a_tiebreak():
    """Twelve held games, then a tiebreak: one serve, then two each, and new ends every six points."""
    return match(["SSSS"] * 12) + [dict(near_serves=near, deuce=k % 2 == 0, swapped=k >= 6, near_won=k % 2 == 0,
                                        sure=score_reader.SURE) for k, near in enumerate(TIEBREAK_SERVES)]


def seen(points, ends=True, sit_down_s=75):
    """The same points as outcome rows of the app; the serve is hit from the right side of the court. The players rest 20 s
    after a point and sit_down_s when they change ends."""
    ev, out, start = [], [], 0
    for k, p in enumerate(points):
        if k:
            start += 60 + int(config.TRACKER_FRAME_RATE * (sit_down_s if p["swapped"] != points[k - 1]["swapped"] else 20))
        side, won = ("near" if p[x] else "far" for x in ("near_serves", "near_won"))
        ev.append(dict(rally_id=k, frame=start, event_type="hit", player_side=side, formation=k, cut_before=False,
                       formation_deuce=p["deuce"],
                       table_y=600 if p["deuce"] == p["near_serves"] else 200))
        out.append(dict(rally_id=k, point=k, start_frame=start, end_frame=start + 60, server=side, winner=won, loser=score_reader.OTHER[won],
                        reason="opponent_error", error_type="net" if k % 2 else None, serve_fault=won != side, n_hits=1 if won != side else 4,
                        unsure=False))
    swaps = {k: p["swapped"] for k, p in enumerate(points)} if ends else None
    return score_reader.add_readings(pd.DataFrame(ev), pd.DataFrame(out), swaps)


class Score(unittest.TestCase):
    def test_right_readings_stay_right(self):
        points = match()
        found, how = score_reader.read(points)
        self.assertEqual([f["near_won"] > 0.5 for f in found], [p["near_won"] for p in points])
        self.assertEqual(how, {})

    def test_a_wrong_winner_that_does_not_fit_the_score_is_corrected(self):
        """The last point of the first game went to the server, or there would have been another point."""
        points = match()
        truth = [p["near_won"] for p in points]
        points[3]["near_won"] = not truth[3]
        out = seen(points)
        out.loc[3, "unsure"] = True
        fixed = score_reader.correct(out)
        self.assertEqual((fixed.winner == "near").tolist(), truth)
        self.assertEqual(fixed.reason[3], "opponent_no_return")
        self.assertFalse(fixed.serve_fault[3])

    def test_the_serving_team_in_doubles_is_likelier_to_have_won(self):
        out = seen(match())
        singles = score_reader.correct(out)
        with patch.object(config, "MATCH_TYPE", "doubles"):
            doubles = score_reader.correct(out)
        served = singles.winner == singles.server
        self.assertGreater((doubles.chance - singles.chance)[served].mean(), 0)
        self.assertLess((doubles.chance - singles.chance)[~served].mean(), 0)

    def test_an_unreturned_serve_the_score_gives_to_the_receiver_is_no_double_fault(self):
        points = match()
        k = next(i for i, p in enumerate(points[1:], 1) if p["near_serves"] != points[i - 1]["near_serves"]
                 and points[i - 1]["near_won"] != points[i - 1]["near_serves"]) - 1        # a game won by the receiver
        points[k]["near_won"] = not points[k]["near_won"]
        out = seen(points)
        out.loc[k, ["reason", "n_hits", "unsure"]] = ["opponent_no_return", 1, True]
        fixed = score_reader.correct(out)
        self.assertNotEqual(fixed.winner[k], fixed.server[k])
        self.assertEqual((fixed.reason[k], bool(fixed.serve_fault[k])), ("not_seen", False))

    def test_a_call_made_by_the_players_stays(self):
        points = match()
        points[3]["near_won"] = not points[3]["near_won"]
        out = seen(points).assign(manual="")
        out.loc[3, "manual"] = "net"
        fixed = score_reader.correct(out)
        self.assertEqual(fixed.winner[3], out.winner[3])
        self.assertEqual(fixed.reason[3], out.reason[3])

    def test_players_dressed_alike_get_their_ends_from_the_score(self):
        points = match()
        self.assertEqual(score_reader.correct(seen(points, ends=False)).swapped.tolist(), [p["swapped"] for p in points])

    def test_players_dressed_alike_who_never_sit_down(self):
        points = match()
        self.assertEqual(score_reader.correct(seen(points, ends=False, sit_down_s=20)).swapped.tolist(), [p["swapped"] for p in points])

    def test_ends_misread_all_match_long_do_not_mislead_the_score(self):
        points = match(GAMES * 2)
        wrong = seen([dict(p, swapped=k // 9 % 2 == 1) for k, p in enumerate(points)])
        wrong["rest"] = seen(points).rest
        out = score_reader.correct(wrong)
        self.assertEqual(out.swapped.tolist(), [p["swapped"] for p in points])
        self.assertEqual(out.winner.tolist(), ["near" if p["near_won"] else "far" for p in points])

    def test_how_sure_the_looks_are_about_the_ends_counts(self):
        points = match()
        for sure, weight in ((0.9, 0.9), (1.0, score_reader.ENDS), (None, score_reader.ENDS)):
            told = [dict(p, swapped=p["swapped"] != (k == 12), **({"ends_sure": sure} if sure else {})) for k, p in enumerate(points)]
            self.assertEqual(score_reader._ends_sure(told[12]), weight)
            found, how = score_reader.read(told)                  # one rally misread does not upset the score
            self.assertEqual([f["near_won"] > 0.5 for f in found], [p["near_won"] for p in points])
            self.assertEqual([f["swapped"] > 0.5 for f in found], [p["swapped"] for p in points])

    def test_a_change_of_ends_rules_out_staying_put(self):
        """Half the winners misread: the format must still come from the ends."""
        rng = np.random.default_rng(1)
        points = [dict(p, near_won=bool(rng.random() < 0.5), sure=score_reader.UNSURE) for p in match(GAMES * 2)]
        self.assertNotIn("stay", score_reader.read(points)[1])

    def test_practice_points_without_games_are_left_alone(self):
        rng = np.random.default_rng(3)
        out = seen([dict(zip(("near_serves", "deuce", "near_won"), map(bool, rng.random(3) < 0.5)), swapped=False)
                    for _ in range(60)])
        self.assertGreaterEqual((score_reader.correct(out).winner == out.winner).mean(), 0.95)

    def test_a_drill_without_games_keeps_every_call_and_server(self):
        """Points to 21, two serves each: no games fit."""
        rng = np.random.default_rng(5)
        points = [dict(near_serves=k // 2 % 2 == 0, deuce=k % 2 == 0, swapped=False, near_won=bool(rng.random() < 0.5)) for k in range(40)]
        out = seen(points)
        self.assertEqual(score_reader.read([dict(p, sure=score_reader.SURE) for p in points])[1], score_reader.NO_GAMES)
        fixed = score_reader.correct(out)
        self.assertEqual(fixed.winner.tolist(), out.winner.tolist())
        self.assertEqual(fixed.server.tolist(), out.server.tolist())

    def test_practice_serves_before_a_match_are_no_points(self):
        """Seven from one spot, then seven from another, as the players warm up."""
        spots = [(True, True)] * 7 + [(False, False)] * 7
        warm_up = [dict(near_serves=n, deuce=d, near_won=k % 3 == 0, swapped=False) for k, (n, d) in enumerate(spots)]
        points = match()
        fixed = score_reader.correct(seen(warm_up + points))
        self.assertEqual(set(fixed.reason[:14]), {"between_points"})
        self.assertTrue(fixed.winner[:14].isna().all())
        self.assertEqual((fixed.winner[14:] == "near").tolist(), [p["near_won"] for p in points])
        self.assertEqual(fixed.practice.sum(), 14)

    def test_hitting_before_a_match_is_no_match(self):
        """Half an hour of rallies, started by the players in turn, and nobody ever lines up to serve."""
        hitting = [dict(near_serves=k % 16 < 8, deuce=k % 5 < 3, near_won=k % 3 == 0, swapped=False) for k in range(32)]
        out = seen(hitting + match())
        fixed = score_reader.correct(out.assign(lined_up=out.index >= 32))
        self.assertTrue(fixed.practice[:32].all())
        self.assertFalse(fixed.practice[32:].any())
        self.assertEqual((fixed.winner[32:] == "near").tolist(), [p["near_won"] for p in match()])

    def test_a_badly_seen_start_is_no_practice(self):
        """Five of the six points of the second game were not seen, so the start fits a match only just."""
        points = [p for k, p in enumerate(match()) if k not in (4, 5, 6, 7, 8)]
        fixed = score_reader.correct(seen(points))
        self.assertFalse(fixed.practice.any())
        self.assertTrue(fixed.winner.notna().all())

    def test_a_match_where_the_line_up_is_seen_only_now_and_then(self):
        out = seen(match())
        fixed = score_reader.correct(out.assign(lined_up=out.index % 3 == 0))
        self.assertFalse(fixed.practice.any())

    def test_play_that_was_left_out_can_be_brought_back(self):
        warm_up = [dict(near_serves=True, deuce=True, near_won=True, swapped=False)] * 7
        out = seen(warm_up + match()).assign(manual="")
        out.loc[2, "manual"] = "winner"
        fixed = score_reader.correct(out)
        self.assertEqual(fixed.winner[2], "near")
        self.assertEqual(fixed.practice.sum(), 6)

    def test_a_report_saved_before_play_was_left_out_keeps_every_point(self):
        warm_up = [dict(near_serves=True, deuce=True, near_won=True, swapped=False)] * 7
        fixed = score_reader.correct(seen(warm_up + match()).drop(columns=["rest", "doubt"]))
        self.assertTrue(fixed.winner.notna().all())

    def test_no_telling_how_long_the_players_rested(self):
        """A highlights video, and a saved report: the times are None."""
        out = seen(match())
        fixed = score_reader.correct(out.assign(rest=pd.Series([None] * len(out), dtype=object)))
        self.assertEqual(fixed.winner.tolist(), out.winner.tolist())

    def test_a_ball_hit_to_the_server_between_points_is_no_point(self):
        """One hit by the player who is not serving, soon after a point, and nobody lined up."""
        points = match()
        stray = dict(points[9], near_serves=not points[9]["near_serves"])
        out = seen(points[:9] + [stray] + points[9:])
        out.loc[9, "doubt"] = score_reader.DOUBT_NO_LINE_UP
        fixed = score_reader.correct(out)
        self.assertEqual(fixed.reason[9], "between_points")
        self.assertEqual((fixed.reason == "between_points").sum(), 1)
        self.assertEqual((fixed.winner.drop(9) == "near").tolist(), [p["near_won"] for p in points])

    def test_a_video_that_never_shows_the_line_ups(self):
        """Not seeing a line-up says something only in a video that shows them: nothing here is taken for balls hit between points."""
        ev = pd.DataFrame([dict(rally_id=r, frame=r * 900, event_type="hit", player_side="near", table_y=600.0, formation=0 if r < shown else -1,
                                cut_before=False, formation_deuce=True) for shown in (1, 8) for r in range(10)])
        out = pd.DataFrame(dict(rally_id=range(10), point=range(10), n_hits=3, server="near", start_frame=np.arange(10) * 900,
                                end_frame=np.arange(10) * 900 + 90))
        hidden, usual = (score_reader.add_readings(e, out) for e in (ev[:10], ev[10:]))
        self.assertEqual(hidden.doubt[1:].tolist(), [score_reader.EXTRA] * 9)
        self.assertEqual(hidden.lined_up.tolist(), [True] + [None] * 9)
        self.assertEqual(usual.doubt[8:].tolist(), [score_reader.DOUBT_NO_LINE_UP] * 2)

    def test_a_serve_played_on_although_it_was_out(self):
        """The same player lines up on the same side again: the first serve was a fault. After a long rally it was a point."""
        ev = pd.DataFrame([dict(rally_id=r, frame=f, event_type=e, player_side=s, table_x=x, table_y=y, formation=r, cut_before=False,
                                formation_deuce=True)
                           for r, at in ((0, 0), (1, 450)) for f, e, s, x, y in
                           ((at, "hit", "near", 0.0, 550.0), (at + 20, "bounce", "", 1900.0 if r == 0 else 1600.0, 200.0),
                            (at + 40, "hit", "far", 2300.0, 200.0), (at + 200, "bounce", "", 500.0, 200.0))])
        out = pd.DataFrame(dict(rally_id=[0, 1], point=[0, 1], n_hits=2, server="near", start_frame=[0, 450], end_frame=[200, 650]))
        self.assertEqual(score_reader.add_readings(ev, out).doubt.tolist(), [score_reader.DOUBT_FAULT, score_reader.EXTRA])
        self.assertEqual(score_reader.add_readings(ev, out.assign(n_hits=6)).doubt.tolist(), [score_reader.EXTRA] * 2)
        self.assertFalse(score_reader.serve_out(ev, 1))

    def test_a_tiebreak_keeps_its_own_order_of_serves(self):
        points = match_with_a_tiebreak()
        fixed = score_reader.correct(seen(points))
        self.assertEqual((fixed.server == "near").tolist(), [p["near_serves"] for p in points])
        self.assertEqual((fixed.winner == "near").tolist(), [p["near_won"] for p in points])

    def test_side_of_the_serve_without_a_line_up(self):
        """No serve formation was seen, so the side comes from where the serve was hit, or from a later piece's line-up."""
        ev = pd.DataFrame([dict(rally_id=k, frame=k * 300, event_type="hit", player_side="near", table_y=600, formation=f, cut_before=False,
                                formation_deuce=False) for k, f in enumerate([-1, -1, 4])])
        out = pd.DataFrame(dict(rally_id=[0, 1, 2], point=[0, 1, 1], n_hits=4, server="near", start_frame=[0, 300, 600],
                                end_frame=[90, 390, 690]))
        self.assertEqual(score_reader.add_readings(ev, out).deuce.tolist(), [True, False, False])

    def test_a_few_points_say_nothing(self):
        out = seen(match()[:5])
        self.assertIs(score_reader.correct(out), out)


if __name__ == "__main__":
    unittest.main()
