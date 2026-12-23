import unittest
import pandas as pd
from score_advice import compare, summarize


def fixture():
    # Player one loses four points, changing ends after two. A first fault
    # followed by a double fault only contributes one loss.
    truth = pd.DataFrame([
        (1, "near", 1, "near", "far", "net"),
        (2, "near", 1, "near", None, "first_fault"),
        (3, "near", 2, "near", "far", "double_fault"),
        (4, "far", 1, "far", "near", "net"),
        (5, "far", 1, "far", "near", "winner"),
    ], columns=["point_id", "target_side", "serve_number", "server", "winner", "ending"])
    truth["near_player"] = truth.target_side.map({"near": "player_1", "far": "player_2"})
    truth["start_frame"] = truth.point_id * 100
    truth["end_frame"] = truth.start_frame + 40
    truth["ending_shot"] = "serve"
    truth["check"] = "ok"
    fixes = [{"id": "errors_net", "points": 4, "top": True, "tier": "headline", "rank": 1},
             {"id": "errors_wide", "points": 3, "top": True, "tier": "headline", "rank": 2}]
    return truth, {"players": {"player_1": {"weaknesses": fixes}}}


class AdviceTests(unittest.TestCase):
    def test_serve_and_end_switch(self):
        r = compare(*fixture(), "player_1")
        self.assertTrue(r["top_ok"])
        self.assertEqual(r["count_errors"], {"errors_net": 2, "errors_wide": 3})
        self.assertEqual(r["within_two"], 1)
        self.assertEqual(summarize([{**r, "useful": None}])["coach"], "unmeasured")

    def test_a_point_lost_on_the_return_counts_as_a_missed_return(self):
        truth, profile = fixture()
        truth.loc[3:, "server"] = "near"                         # the opponent serves the last two
        truth.loc[3:, "ending_shot"] = ["return", "serve"]
        profile["players"]["player_1"]["weaknesses"] = [
            {"id": "missed_returns", "points": 2, "top": True, "tier": "headline", "rank": 1}]
        r = compare(truth, profile, "player_1")
        self.assertEqual(r["count_errors"], {"missed_returns": 0})

    def test_the_reasons_for_being_beaten_count_together(self):
        truth, profile = fixture()
        truth.loc[[0, 3], "ending"] = "winner"
        profile["players"]["player_1"]["weaknesses"] = [
            {"id": "double_faults", "points": 2, "top": True, "tier": "headline", "rank": 1},
            {"id": "opponent_at_net", "points": 1, "top": False, "tier": "headline"},
            {"id": "out_of_position", "points": 2, "top": False, "tier": "headline"}]
        r = compare(truth, profile, "player_1")
        self.assertEqual(r["report_top"], ["opponent_winners"])
        self.assertEqual(r["count_errors"], {"double_faults": 1, "opponent_winners": 0})

    def test_missing_and_tied_reports(self):
        truth, profile = fixture()
        fixes = profile["players"]["player_1"]["weaknesses"]
        fixes[1]["points"] = 4
        self.assertFalse(compare(truth, profile, "player_1")["top_ok"])
        fixes.clear()
        r = compare(truth, profile, "player_1")
        self.assertFalse(r["top_ok"])
        self.assertEqual(r["missing"], ["errors_net"])

    def test_reject_unchecked_data(self):
        truth, profile = fixture()
        for field in ("ending_shot", "check", "near_player"):
            with self.assertRaises(ValueError):
                compare(truth.assign(**{field: ""}), profile, "player_1")
        with self.assertRaises(ValueError):
            compare(truth, dict(profile, match={"partial": True}), "player_1")


if __name__ == "__main__":
    unittest.main()
