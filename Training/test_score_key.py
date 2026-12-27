"""The answer key: which row plays at the near end at each point of a tiebreak. No private videos required."""
import unittest
from unittest.mock import patch

import pandas as pd

import score_vs_scoreboard as key


def tiebreak(points, games=("6", "6")):
    """The scoreboard of a tiebreak that the top row wins to nothing."""
    score = lambda n: str(((games[0],), str(n), (games[1],), "0", None))
    return pd.DataFrame({"point": range(1, points + 1), "score_before": [score(n) for n in range(points)],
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


if __name__ == "__main__":
    unittest.main()
