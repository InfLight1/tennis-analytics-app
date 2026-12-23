import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import config
import player_appearance
import player_identity


def track(tid, x, start=0, end=20, y=400):
    return [dict(type="player", track_id=tid, frame=f, table_x=x, table_y=y) for f in range(start, end)]


class Singles(unittest.TestCase):
    def test_handoff_rejects_simultaneous_players_and_missing_opponent(self):
        for rows in (track(1, 1900) + track(2, 2300) + track(3, 100),
                     track(1, 1900, start=10) + track(2, 2300, end=11) + track(3, 100, end=6)):
            window = pd.DataFrame(rows)
            counts = window.groupby("track_id").size()
            self.assertIsNone(player_identity._singles_handoff(window, counts, counts, 20))

    @patch.object(config, "MATCH_TYPE", "singles")
    def test_far_track_handoff_with_tied_hit_counts(self):
        events = pd.DataFrame([dict(rally_id=1, frame=f, event_type="hit",
                                    player_side=f"track_{t}", rally_start_frame=0, rally_end_frame=19)
                               for f, t in [(1, 2), (7, 3), (15, 1)]])
        rows = track(1, 1900, start=10) + track(2, 2300, end=11) + track(3, 100)
        labels, _ = player_identity.compute_rally_near_far_labels(pd.DataFrame(rows), events)
        self.assertEqual(labels[1], {"track_1": "far", "track_2": "far", "track_3": "near"})


class Teams(unittest.TestCase):
    def setUp(self):
        mode = patch.object(config, "MATCH_TYPE", "doubles")
        mode.start()
        self.addCleanup(mode.stop)
        self.events = pd.DataFrame([dict(rally_id=1, frame=f, event_type="hit", player_side=f"track_{t}",
                                         table_x=x, rally_start_frame=0, rally_end_frame=19)
                                    for f, t, x in [(0, 1, 1900), (6, 3, 500), (11, 2, 2400), (19, 5, 100)]])

    def test_partners_stay_together_after_track_change(self):
        rows = (track(1, -10) + track(2, 870) + track(3, 2400) + track(4, 1440, end=10)
                + track(5, 1500, start=10) + track(6, 1800, y=-410) + track(7, 200, end=6))
        labels, qa = player_identity.compute_rally_near_far_labels(pd.DataFrame(rows), self.events)
        self.assertEqual(labels[1], {"track_1": "near", "track_2": "near", "track_3": "far",
                                     "track_4": "far", "track_5": "far"})
        self.assertEqual(qa.four_visible_frames.iloc[0], 20)
        relabeled = player_identity.relabel_events_to_near_far(self.events, labels)
        self.assertEqual(relabeled.player_side.tolist(), ["near", "far", "near", "far"])

    def test_one_team_is_insufficient(self):
        rows = track(1, 150) + track(2, 900) + track(3, 1100, end=10) + track(3, 1300, start=10)
        labels, qa = player_identity.compute_rally_near_far_labels(pd.DataFrame(rows), self.events)
        self.assertEqual(labels, {})
        self.assertFalse(qa.resolved.iloc[0])
        self.assertTrue(player_identity.relabel_events_to_near_far(self.events, labels).player_side.eq("unknown").all())

    def test_a_video_without_players_has_nobody_on_court(self):
        nobody = pd.DataFrame(columns=["frame", "type", "x1", "y1", "x2", "y2", "confidence"])
        self.assertEqual(len(player_appearance.people_on_court(nobody, np.eye(3))), 0)

    def test_shirts_are_read_only_from_players_on_this_court(self):
        """1 cm = 1 pixel; two people play on the next court and one stands nearer to the camera there."""
        spots = {"near": (-60, 300), "near partner": (700, 600), "far": (2400, 500), "far partner": (1700, 200),
                 "next court near": (-150, 1900), "next court far": (2500, -900)}
        rows = pd.DataFrame([dict(frame=0, type="player", x1=x - 20, x2=x + 20, y1=y - 150, y2=y, confidence=0.8)
                             for x, y in spots.values()], index=list(spots))
        still = np.eye(3)
        for kind, players in (("doubles", {"near", "near partner", "far", "far partner"}), ("singles", {"near", "far"})):
            seen = rows if kind == "doubles" else rows.drop(index=["near partner", "far partner"])
            with patch.object(config, "MATCH_TYPE", kind):
                self.assertEqual(set(player_appearance.people_on_court(seen, still)), players)


if __name__ == "__main__":
    unittest.main()
