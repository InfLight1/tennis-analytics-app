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

    @staticmethod
    def _ends(near, far):
        """Changes of ends read from the two shirts seen on each side in every rally."""
        ids = list(range(1, len(near) + 1))
        sigs = {r: (np.array(n, float), np.array(f, float)) for r, n, f in zip(ids, near, far)}
        swaps = player_appearance._team_swaps(sigs, ids, ids)
        return None if swaps is None else [swaps[r] for r in ids]

    def test_partner_shirts_do_not_trigger_end_changes(self):
        """One partner hidden, or the two trading places, is still the same team."""
        red, blue, white, green = [90, 180, 160], [60, 130, 80], [230, 128, 128], [100, 90, 150]
        near = [[red, blue], [blue, red], [red], [blue], [blue, red], [red, blue], [blue], [red]]
        far = [[white, green], [green], [green, white], [white], [white, green], [green], [white], [green, white]]
        self.assertEqual(self._ends(near, far), [False] * 8)
        self.assertEqual(self._ends(near + far, far + near), [False] * 8 + [True] * 8)

    def test_teams_in_the_same_shirts_cannot_be_told_apart(self):
        same = [[[90, 180, 160], [92, 178, 161]]] * 6
        self.assertIsNone(self._ends(same, same))


if __name__ == "__main__":
    unittest.main()
