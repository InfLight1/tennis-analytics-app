"""Following the score to correct single misread points. Run: python test_score_reader.py"""
import unittest

import numpy as np
import pandas as pd

import score_reader
import scoring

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


def seen(points, ends=True):
    """The same points as outcome rows of the app; the serve is hit from the right side of the court."""
    ev, out = [], []
    for k, p in enumerate(points):
        side, won = ("near" if p[x] else "far" for x in ("near_serves", "near_won"))
        ev.append(dict(rally_id=k, frame=k * 300, event_type="hit", player_side=side, formation=k, cut_before=False,
                       formation_deuce=p["deuce"],
                       table_y=600 if p["deuce"] == p["near_serves"] else 200))
        out.append(dict(rally_id=k, point=k, start_frame=k * 300, end_frame=k * 300 + 60, server=side, winner=won, loser=score_reader.OTHER[won],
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

    def test_practice_serves_before_a_match_are_no_points(self):
        """Seven from one spot, then seven from another, as the players warm up."""
        spots = [(True, True)] * 7 + [(False, False)] * 7
        warm_up = [dict(near_serves=n, deuce=d, near_won=k % 3 == 0, swapped=False) for k, (n, d) in enumerate(spots)]
        points = match()
        fixed = score_reader.correct(seen(warm_up + points))
        self.assertEqual(set(fixed.reason[:14]), {"between_points"})
        self.assertTrue(fixed.winner[:14].isna().all())
        self.assertEqual((fixed.winner[14:] == "near").tolist(), [p["near_won"] for p in points])
        self.assertEqual(fixed.server_points.iloc[14], 0)
        self.assertEqual(fixed.practice.sum(), 14)

    def test_hitting_before_a_match_is_no_match(self):
        """Half an hour of rallies, started by the players in turn, and nobody ever lines up to serve."""
        hitting = [dict(near_serves=k % 16 < 8, deuce=k % 5 < 3, near_won=k % 3 == 0, swapped=False) for k in range(32)]
        out = seen(hitting + match())
        fixed = score_reader.correct(out.assign(lined_up=out.index >= 32))
        self.assertTrue(fixed.practice[:32].all())
        self.assertFalse(fixed.practice[32:].any())
        self.assertEqual((fixed.winner[32:] == "near").tolist(), [p["near_won"] for p in match()])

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
        out.loc[9, "doubt"] = score_reader.DOUBT_LONE_HIT
        fixed = score_reader.correct(out)
        self.assertEqual(fixed.reason[9], "between_points")
        self.assertEqual((fixed.reason == "between_points").sum(), 1)
        self.assertEqual((fixed.winner.drop(9) == "near").tolist(), [p["near_won"] for p in points])

    def test_a_serve_played_on_although_it_was_out(self):
        """The same player lines up on the same side again: the first serve was a fault, however long they played on."""
        ev = pd.DataFrame([dict(rally_id=r, frame=f, event_type=e, player_side=s, table_x=x, table_y=y, formation=r, cut_before=False,
                                formation_deuce=True)
                           for r, at in ((0, 0), (1, 450)) for f, e, s, x, y in
                           ((at, "hit", "near", 0.0, 550.0), (at + 20, "bounce", "", 1900.0 if r == 0 else 1600.0, 200.0),
                            (at + 40, "hit", "far", 2300.0, 200.0), (at + 200, "bounce", "", 500.0, 200.0))])
        out = pd.DataFrame(dict(rally_id=[0, 1], point=[0, 1], n_hits=2, server="near", start_frame=[0, 450], end_frame=[200, 650]))
        self.assertEqual(score_reader.add_readings(ev, out).doubt.tolist(), [score_reader.DOUBT_FAULT, score_reader.EXTRA])
        self.assertFalse(score_reader.serve_out(ev, 1))

    def test_a_tiebreak_keeps_its_own_order_of_serves(self):
        points = match_with_a_tiebreak()
        fixed = score_reader.correct(seen(points))
        self.assertEqual((fixed.server == "near").tolist(), [p["near_serves"] for p in points])
        self.assertEqual((fixed.winner == "near").tolist(), [p["near_won"] for p in points])
        self.assertEqual(fixed.tiebreak.tolist(), [False] * 48 + [True] * 12)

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


class Scoreboard(unittest.TestCase):
    """GAMES in turn, player_1 serving first: hold, break, hold, hold, break, so 3-2 before the last game."""

    def board(self, points, **changed):
        """changed: {column: {row: value}}, set by the players."""
        out = seen(points)
        for column, values in changed.items():
            out["manual"] = ["net" if k in values else "" for k in out.index]
            out.loc[list(values), column] = list(values.values())
        rows, _ = scoring.score_match_near_far(score_reader.correct(out), None)
        return rows.before.tolist()

    def test_a_server_set_by_the_players_does_not_turn_the_score_around(self):
        self.assertEqual([b["pts"] for b in self.board(match(), server={2: "far"})[:5]], [[0, 0], [1, 0], [2, 0], [3, 0], [0, 0]])

    def test_a_tiebreak_starts_even_if_the_point_before_it_was_missed(self):
        points = match_with_a_tiebreak()
        before = self.board(points[:47] + points[48:])[47:]
        self.assertEqual(before[0], {"pts": [0, 0], "games": [6, 6], "sets": [], "tb": True})
        self.assertEqual(sum(before[-1]["pts"]), 11)

    def test_points_before_the_first_game_are_no_game(self):
        rows = seen(match()[:2]).assign(server_points=[np.nan, 0], returner_points=[np.nan, 0], no_ad=False)
        before = scoring.score_match_near_far(rows, None)[0].before.tolist()
        self.assertEqual((before[1]["games"], before[1]["pts"]), ([0, 0], [0, 0]))

    def test_deuce_games_and_missed_points(self):
        points = match()
        whole = self.board(points)
        self.assertEqual([b["pts"] for b in whole[:5]], [[0, 0], [1, 0], [2, 0], [3, 0], [0, 0]])
        self.assertEqual(whole[-1]["games"], [3, 2])
        # The app never saw one point in the middle and one that ended a game: everything after them still has the right score.
        kept = [k for k in range(len(points)) if k not in (6, 14)]
        self.assertEqual(self.board([points[k] for k in kept])[-8:], whole[-8:])


if __name__ == "__main__":
    unittest.main()
