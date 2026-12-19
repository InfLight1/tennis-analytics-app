"""Regression tests for unresolved contacts in player reports."""
import unittest
import pandas as pd
import report
import rally_outcomes


class ReportIdentity(unittest.TestCase):
    def test_unassigned_contact_remains_in_sequence(self):
        raw = pd.DataFrame({
            "player_side": ["player_1", "track_62", None],
            "rally_id": [1]*3, "frame": [10, 60, 80],
            "event_type": ["hit", "hit", "bounce"],
            "in_bounds": [None, None, True],
            "table_x": [500]*3, "table_y": [400]*3,
        })
        events, review = report._report_events(raw, 30)
        self.assertEqual(raw.iloc[1].player_side, "track_62")
        self.assertEqual(review, [{"frame": 60, "rally_id": 1, "seconds": 2}])
        self.assertEqual(events.frame.tolist(), [10, 60, 80])
        self.assertEqual(events.player_side.dropna().tolist(), ["player_1"])
        self.assertEqual(rally_outcomes.rally_outcomes(events).iloc[0].reason, "ambiguous")
        self.assertTrue(rally_outcomes.per_shot_outcomes(events).empty)

    def test_missing_players(self):
        events = pd.DataFrame({"player_side": [float("nan")], "event_type": ["hit"],
                               "frame": [45], "rally_id": [2]})
        self.assertEqual(report._report_events(events, 30)[1][0]["seconds"], 1.5)


if __name__ == "__main__":
    unittest.main()
