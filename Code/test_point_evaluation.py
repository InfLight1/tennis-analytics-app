"""Offline checks for one-to-one matching and the release metric denominators."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import evaluate_rally_outcomes as ev
import score_test_set


def label(i, start, end, ending="winner", winner="near", number=1):
    return dict(point_id=i, start_frame=start, end_frame=end, server="near",
                ending=ending, winner=winner, serve_number=number, check="ok")


def prediction(i, start, end, reason="opponent_no_return", winner="near", fault=False):
    return dict(rally_id=i, start_frame=start, end_frame=end, server="near", winner=winner,
                reason=reason, error_type="net", serve_fault=fault,
                loser="near" if winner == "far" else "far")


def score(labels, predicted, interval=None):
    return ev.score_outcomes(pd.DataFrame(labels), pd.DataFrame(predicted), interval)


class TestEvaluation(unittest.TestCase):
    def test_partial_or_duplicate_sides_never_count_as_winner_calls(self):
        labels = [label(1, 40, 110), label(2, 300, 420)]
        pred = [dict(prediction(1, 40, 110), loser="track_95"),
                dict(prediction(2, 300, 420), loser="near")]
        d = score(labels, pred, (0, 500))
        self.assertTrue(d.found.all())
        self.assertFalse(d.decided.any())
        self.assertFalse(d.winner_ok.any())
        self.assertFalse(d.ending_ok.any())
        self.assertEqual(d.attrs["awarded"], 0)

    def test_reviewed_tracking_covers_both_serves(self):
        labels = pd.DataFrame([label(1, 0, 10, "first_fault", None),
                               label(2, 60, 80, "double_fault", "far", 2), label(3, 120, 160)])
        self.assertIsNone(score_test_set.tracked_points(labels))
        labels["tracked"] = ["no", "yes", "yes"]
        self.assertEqual(score_test_set.tracked_points(labels), 1)
        labels.loc[0, "tracked"] = ""
        self.assertIsNone(score_test_set.tracked_points(labels))
        with self.assertRaises(ValueError):
            score_test_set.review_status(labels, True)
        labels["ending_shot"] = "serve"
        self.assertTrue(score_test_set.review_status(labels, True))
        with self.assertRaises(ValueError):
            score_test_set.review_status(labels.assign(check="todo"), True)
        with self.assertRaises(ValueError):
            score([label(1, 0, 40), label(2, 20, 80)], [])

    def test_first_fault_not_winner_and_double_fault_separate(self):
        d = score([label(1, 0, 10, "first_fault", None), label(2, 120, 135, "double_fault", "far", 2)],
                  [prediction(1, 0, 10, "first_serve_fault", None, True),
                   prediction(2, 120, 135, "opponent_error", "far", True)])
        self.assertEqual(d.winner_ok.tolist(), [False, True])
        self.assertEqual(d.ending_ok.tolist(), [False, True])
        self.assertEqual(d.fault_ok.tolist(), [True, False])

    def test_only_one_point_can_claim_a_long_rally(self):
        d = score([label(1, 0, 20), label(2, 80, 170)], [prediction(1, 0, 170)])
        self.assertEqual(d.found.tolist(), [False, True])
        self.assertEqual(d.winner_ok.sum(), 1)

    def test_missing_undecided_and_dead_time(self):
        gt = [label(1, 40, 70), label(2, 220, 290), label(3, 390, 410)]
        pred = [prediction(1, 40, 70), prediction(2, 110, 130),
                prediction(3, 220, 290, "ambiguous", None),
                prediction(4, 390, 410, "no_hit_detected", None),
                prediction(5, 490, 500, "between_points", None), prediction(6, 700, 800)]
        d = score(gt, pred, (0, 600))
        self.assertEqual(d.found.tolist(), [True, True, False])
        self.assertEqual(d.ending_ok.sum(), 1)
        self.assertEqual((d.attrs["extra_points"], d.attrs["awarded"]), (1, 2))
        self.assertNotIn("extra_points", score(gt, pred).attrs)
        self.assertFalse(score(gt, []).found.any())

    def test_unreviewed_and_broken_labels_rejected(self):
        for row in [dict(label(1, 0, 10), check=""), label(1, 0, 10, number=2),
                    label(1, 0, 10, "first_fault"), label(1, 0, 10, "double_fault", "far")]:
            with self.assertRaises(ValueError):
                score([row], [])

    def test_legacy_faults_not_in_manifest_denominator(self):
        gt = pd.DataFrame([label(1, 0, 10, "net", "far"), label(2, 120, 300)]).drop(columns="serve_number")
        out = pd.DataFrame([prediction(1, 0, 10, "first_serve_fault", None, True)])
        with tempfile.TemporaryDirectory() as tmp, patch.object(ev.rally_outcomes, "rally_outcomes", return_value=out):
            root = Path(tmp)
            gt.to_csv(root / "truth.csv", index=False)
            out.to_csv(root / "events.csv", index=False)
            manifest = root / "manifest.csv"
            manifest.write_text("match_id,role,type,court,spot,events,truth\n"
                                "one,train,singles,home,fence,events.csv,truth.csv\n")
            with contextlib.redirect_stdout(io.StringIO()):
                result = score_test_set.score(manifest)
            self.assertEqual(result.points.tolist(), [1])
            self.assertEqual(result.right.tolist(), [0])


if __name__ == "__main__":
    unittest.main()
