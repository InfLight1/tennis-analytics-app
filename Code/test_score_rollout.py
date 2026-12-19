import tempfile
from pathlib import Path
import unittest

from score_rollout import filming, trials, uploads


class Rollout(unittest.TestCase):
    def test_strict_time_and_include_failures(self):
        row = dict(video_seconds=3600, elapsed_seconds=1199, result="report")
        self.assertIsNone(uploads([])["at_least_95_percent"])
        self.assertIsNone(uploads([dict(row, video_seconds=4)])["every_hour_trial_under_20"])
        self.assertTrue(uploads([row])["every_hour_trial_under_20"])
        self.assertFalse(uploads([dict(row, elapsed_seconds=1200)])["every_hour_trial_under_20"])
        for result in ("timeout", "error", "partial"):
            sample = [row]*19 + [dict(row, result=result, elapsed_seconds="")]
            self.assertTrue(uploads(sample)["at_least_95_percent"])
            self.assertFalse(uploads(sample)["every_hour_trial_under_20"])
            self.assertFalse(uploads(sample[1:])["at_least_95_percent"])

    def test_three_unassisted_starts(self):
        row = dict(teammate="yes", started="yes", alone="yes", seconds=179)
        self.assertTrue(filming([row]*3)["all_three"])
        self.assertIsNone(filming([row, row, dict(row, teammate="no")])["all_three"])
        for bad in (dict(seconds=180), dict(started="no", seconds=""), dict(alone="no")):
            self.assertFalse(filming([row, row, dict(row, **bad)])["all_three"])

    def test_repeated_participant(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "log.csv"
            p.write_text("person,group\nP1,team\np1,team\n")
            with self.assertRaises(ValueError):
                trials(p, "person")


if __name__ == "__main__":
    unittest.main()
