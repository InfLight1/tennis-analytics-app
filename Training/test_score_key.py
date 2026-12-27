"""The answer key: which row plays at the near end, which score changes are one point, and where a point ends. No private
videos required."""
import unittest
from unittest.mock import patch

import pandas as pd

import score_vs_scoreboard as key


def tiebreak(points, games=("6", "6")):
    """The scoreboard of a tiebreak that the top row wins to nothing."""
    score = lambda n: str(((games[0],), str(n), (games[1],), "0", None))
    return pd.DataFrame({"point": range(1, points + 1), "winner_row": 0, "score_before": [score(n) for n in range(points)],
                         "score_after": [score(n + 1) for n in range(points)]})


class Key(unittest.TestCase):
    def near_rows(self, ends, games=("6", "6")):
        with patch.dict(key.NEAR_AT_START, {"match": 0}), patch.dict(key.TIEBREAK_ENDS, {"match": ends} if ends else {}):
            return key.sides(tiebreak(14, games), "match")

    def test_ends_change_every_six_points(self):
        self.assertEqual(self.near_rows(None), [0] * 6 + [1] * 6 + [0] * 2)

    def test_ends_change_after_one_point_then_every_four(self):
        self.assertEqual(self.near_rows("after 1, then every 4"), [0] + [1] * 4 + [0] * 4 + [1] * 4 + [0])

    def test_a_tiebreak_in_place_of_a_third_set(self):
        """The board still shows the last set's games."""
        self.assertEqual(self.near_rows("after 1, then every 4", ("2", "6")), [0] + [1] * 4 + [0] * 4 + [1] * 4 + [0])

    def test_players_who_stay_put(self):
        self.assertEqual(self.near_rows("never"), [0] * 14)

    def test_the_key_stops_where_the_scoreboard_loses_the_play(self):
        with patch.dict(key.FOLLOWS_UNTIL, {"match": 9}), patch.object(key.pd, "read_csv", return_value=tiebreak(14)):
            self.assertEqual(key.load_truth("match").point.max(), 9)
            self.assertEqual(key.load_truth("another").point.max(), 14)

    def test_two_points_in_one_change_are_not_scored(self):
        """The board went from 40-15 to 15-0 in the next game: who won the last clip is not the row that won the game."""
        board = lambda *scores: pd.DataFrame({"point": [1], "winner_row": [0], "score_before": [str(scores[0])], "score_after": [str(scores[1])]})
        before, won, next_game = (("1",), "40", ("3",), "15", 0), (("2",), "0", ("3",), "0", 1), (("2",), "0", ("3",), "15", 1)
        for after, scored in ((won, True), (next_game, False)):
            with patch.object(key.pd, "read_csv", return_value=board(before, after)):
                self.assertEqual(key.load_truth("match").winner_row.notna().all(), scored)

    def test_a_point_ends_at_the_cut_its_board_change_belongs_to(self):
        truth = pd.DataFrame({"time_s": [10.0, 20.0, 30.0]})
        self.assertEqual(list(key.point_ends(truth, [230, 590, 640], 30)), [300, 590, 900])
        self.assertEqual(list(key.point_ends(truth, [], 30)), [300, 600, 900])


if __name__ == "__main__":
    unittest.main()
