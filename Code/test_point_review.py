"""Review edits use only synthetic events and a temporary local web app."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import accounts
import modal_app as m
import player_profile
import point_review as review
from test_rally_outcomes import ev

P1, P2 = player_profile.PLAYERS
JOB = "abcde0000001"


def sample():
    events = pd.DataFrame([ev(1, 20, "hit", "near", 100, 200),
                           ev(2, 160, "hit", "near", 110, 300),
                           ev(2, 190, "net", None, 1188),
                           ev(3, 900, "hit", "near", 200, 400),
                           ev(3, 929, "hit", "far", 2100, 200),
                           ev(3, 951, "net", None, 1188)])
    events["shot_type"] = "serve"
    profile = player_profile.build_profiles(events, names={P1: "Alex", P2: "Sam"},
                                            end_swaps={3: True}, fps=30)
    return json.loads(json.dumps(profile, allow_nan=False))


def choice(ending="net", server=P1, winner=P2):
    return dict(server=server, winner=winner, ending=ending)


class Scoring(unittest.TestCase):
    def test_dismissing_first_fault_cancels_an_automatic_double_fault(self):
        events = pd.DataFrame([ev(1, 20, "hit", "near", 0, 100), ev(1, 45, "net", None, 1188),
                               ev(2, 300, "hit", "near", 0, 100), ev(2, 328, "net", None, 1188)])
        events["shot_type"] = "serve"
        base = player_profile.build_profiles(events, fps=30)
        self.assertEqual(base["match"]["points_scored"], 1)
        edits = review.change(base, {}, 1, choice("no_point", None, None))
        view = review.project(base, edits)
        self.assertEqual(view["match"]["points_scored"], 0)
        self.assertEqual(view["review"]["uncertain_serve"][0]["rally_id"], 2)
        self.assertEqual(view["players"][P1]["stats"]["serve"]["double_faults"], 0)
        # Explicit confirmation still works if the first fault was never filmed.
        view = review.project(base, review.change(base, edits, 2, choice("double_fault")))
        self.assertEqual(view["match"]["points_scored"], 1)
        self.assertEqual(view["players"][P1]["stats"]["serve"]["double_faults"], 1)

    def test_a_report_from_before_the_fix_list_changed_is_counted_again(self):
        base = sample()
        old = json.loads(json.dumps(base))
        del old["fixes"]
        for player in old["players"].values():
            del player["stats"]["lost_by"]["missed_returns"]
        view = review.project(old, {})
        self.assertEqual({p: view["players"][p]["weaknesses"] for p in (P1, P2)},
                         {p: base["players"][p]["weaknesses"] for p in (P1, P2)})
        self.assertFalse(any("reviewed clip" in note for note in view["coverage"]["notes"]))
        self.assertNotIn("automatic_possible", view["coverage"])             # the page would say it was reviewed
        self.assertNotIn("missed_returns", review.project(old, {}, recount=False)["players"][P1]["stats"]["lost_by"])

    def test_an_unsure_call_leaves_the_list_once_it_is_reviewed(self):
        base = sample()
        for attempt in base["_review_basis"]["attempts"]:
            attempt["unsure"] = attempt["rally_id"] == 3
        ids = lambda view, group: [clip["rally_id"] for clip in view["review"][group]]
        view = review.project(base, review.change(base, {}, 2, choice()))
        self.assertEqual((ids(view, "unsure"), ids(view, "reviewed")), ([3], [2]))
        self.assertNotIn(3, ids(view, "called"))
        view = review.project(base, review.change(view, {}, 3, choice()))
        self.assertEqual((ids(view, "unsure"), ids(view, "reviewed")), ([], [3]))

    def test_fault_and_replay_do_not_award_points(self):
        base = sample()
        original = json.dumps(base)
        edits = review.change(base, {}, 1, choice("first_fault", P1, None))
        edits = review.change(base, edits, 2, choice("double_fault"))
        view = review.project(base, edits)
        self.assertEqual(view["match"]["points_scored"], 2)
        self.assertEqual(view["players"][P1]["stats"]["serve"]["double_faults"], 1)
        self.assertEqual(view["players"][P1]["stats"]["serve"]["second_serves"], 1)
        self.assertEqual(view["points"][0]["winner"], None)
        self.assertEqual(view["points"][1]["winner"], P2)
        self.assertEqual(view["points"][2]["near"], P2)
        self.assertEqual(view["points"][2]["pts"], [0, 1])
        self.assertEqual(view["coverage"]["automatic_decided"], 1)
        removed = review.project(base, review.change(base, edits, 2, choice("no_point", None, None)))
        self.assertEqual(removed["coverage"]["possible_points"], 1)
        self.assertEqual(removed["players"][P1]["stats"]["serve"]["double_faults"], 0)
        self.assertEqual(json.dumps(base), original)
        self.assertNotIn("_review_basis", view)

    def test_a_clip_the_app_left_out_can_be_made_a_point(self):
        base = sample()
        for attempt in base["_review_basis"]["attempts"]:
            if attempt["rally_id"] == 3:
                attempt.update(reason="between_points", winner=None, loser=None)
        view = review.project(base, review.change(base, {}, 2, choice()))
        self.assertEqual([(c["rally_id"], c["ending"]) for c in view["review"]["left_out"]], [(3, "no_point")])
        both = review.project(base, review.change(view, {"2": choice()}, 3, choice("winner", P2, P2)))
        self.assertEqual(both["match"]["points_scored"], view["match"]["points_scored"] + 1)
        self.assertFalse(both["review"]["left_out"])

    def test_practice_stays_left_out_until_a_player_makes_it_a_point(self):
        base = sample()
        for attempt in base["_review_basis"]["attempts"]:
            attempt["practice"] = False
        first = base["_review_basis"]["attempts"][0]
        first.update(practice=True, reason="between_points", winner=None, loser=None)
        base["match"]["cut_minutes"] = 60
        other = next(a["rally_id"] for a in base["_review_basis"]["attempts"][1:])
        view = review.project(base, review.change(base, {}, other, choice()))
        self.assertEqual(view["match"]["cut_minutes"], 60)
        self.assertGreaterEqual(view["coverage"]["practice_s"], 0)
        self.assertEqual([r["rally_id"] for r in view["review"]["left_out"] if r.get("practice")], [first["rally_id"]])
        view = review.project(base, review.change(base, {}, first["rally_id"], choice()))
        self.assertNotIn("practice_s", view["coverage"])
        self.assertFalse(any(r.get("practice") for rows in view["review"].values() for r in rows))

    def test_patterns_clip_and_side_after_changeover(self):
        base = sample()
        edits = review.change(base, {}, 3, choice("wide", P2, P1))
        view = review.project(base, edits)
        self.assertEqual(view["points"][2]["winner"], P1)
        pattern = next(w for w in view["players"][P2]["weaknesses"] if w["id"] == "errors_wide")
        self.assertEqual(pattern["points"], 1)
        self.assertEqual(pattern["moments"], [31])
        self.assertEqual(review.project(base, review.change(base, edits, 3, None))["players"], base["players"])

    def test_invalid_edits(self):
        base = sample()
        for rid, d in [(True, choice()), (77, choice()), (1, {}), (1, None),
                       (1, choice("first_fault")), (2, choice("double_fault", P1, P1)),
                       (1, choice("ace")), (1, choice("net", None)), (1, choice("unknown"))]:
            with self.assertRaises(review.ReviewError):
                review.change(base, {}, rid, d)


class TeamReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = {}
        for obj, name, val in [(m, "JOBS_DIR", tmp.name), (m, "volume", Mock()),
                               (m, "_r2", lambda: None), (accounts, "PW_ROUNDS", 10),
                               (m.modal.Dict, "from_name", Mock(return_value=store))]:
            patcher = patch.object(obj, name, val)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.db = accounts.Accounts(store)
        db = self.db
        _, team = db.create_team("Court", "coach", "offline1", "Coach")
        for u in ("alex", "sam"):
            db.join_team(team["code"], u, "offline1", u.title())
        db.set_owner(JOB, "alex")
        db.claim("alex", JOB, P1, "2026-12-18")
        db.claim("sam", JOB, P2, "2026-12-18")
        self.h = {u: {"x-session": db.new_session(u)} for u in ("coach", "alex", "sam")}
        root = Path(tmp.name) / JOB
        root.mkdir()
        self.path = root / "profile.json"
        self.path.write_text(json.dumps(sample()))
        (root / "insights.json").write_text('{"players": {}}')
        (root / "status.json").write_text('{"stage": "done", "profile": {"old": true}}')
        self.client = TestClient(m.web_app.get_raw_f()())
        self.addCleanup(self.client.close)
        self.url = f"/api/job/{JOB}/review"

    def read(self, u="alex"):
        response = self.client.get(f"/api/profile/{JOB}", headers=self.h[u])
        response.raise_for_status()
        return response.json()

    def test_old_reports_say_what_a_fix_is_counted_out_of(self):
        old = sample()
        for player in old["players"].values():
            for p in player["weaknesses"] + player["strengths"]:
                del p["out_of"]
        fresh, view = sample(), review.project(old, {}, recount=False)
        for p in (P1, P2):
            for kind in ("weaknesses", "strengths"):
                self.assertEqual([x["out_of"] for x in view["players"][p][kind]], [x["out_of"] for x in fresh["players"][p][kind]])

    def test_a_reason_goes_when_somebody_else_won_the_point(self):
        base = sample()
        rows = base["_review_basis"]["attempts"]
        row = next(r for r in rows if r["rally_id"] == 3)                    # the far player missed into the net
        self.assertEqual((row["reason"], row["loser"]), ("opponent_error", "far"))
        row["beaten_by"] = "opponent_at_net"
        far = next(p for p in (P1, P2) if base["_review_basis"]["near"]["3"] != p)
        near = P1 if far == P2 else P2
        cause = lambda winner, loser: review.project(base, {"3": choice("winner", near, winner)})["players"][loser]["stats"]["lost_by"]["beaten_by"]
        self.assertEqual(cause(far, near)["opponent_at_net"], 1)             # the last shot seen won it after all
        self.assertEqual(cause(near, far)["opponent_at_net"], 0)             # an unseen shot did

    def test_a_correction_keeps_the_tips_that_still_hold(self):
        saved = json.loads(self.path.read_text())
        tips = {pid: {"game_summary": "s", "insights": [{"pattern_id": w["id"]} for w in pl["weaknesses"] + pl["strengths"]]}
                for pid, pl in saved["players"].items()}
        (self.path.parent / "insights.json").write_text(json.dumps({"players": tips}))
        base = self.read()
        self.assertEqual(base["insights"]["players"], tips)
        body = dict(base["review_access"], rally_id=1, decision=choice())
        self.assertEqual(self.client.post(self.url, headers=self.h["alex"], json=body).status_code, 200)
        changed = self.read()
        shown = {pid: {t["pattern_id"] for t in pl["insights"]} for pid, pl in changed.get("insights", {"players": {}})["players"].items()}
        for pid, pl in changed["players"].items():
            was = {w["id"]: w["points"] for w in saved["players"][pid]["weaknesses"]}
            for w in pl["weaknesses"]:
                if w["points"] != was.get(w["id"]):
                    self.assertNotIn(w["id"], shown.get(pid, set()))

    def test_shared_report_undo_and_cleanup(self):
        before = self.path.read_bytes()
        base = self.read()
        self.assertIn("insights", base)
        self.assertNotIn("_review_basis", base)
        self.assertNotIn("review_access", self.read("sam"))
        body = dict(base["review_access"], rally_id=1, decision=choice())
        save = self.client.post(self.url, headers=self.h["alex"], json=body)
        self.assertEqual(save.status_code, 200, save.text[:100])
        changed = self.read("sam")
        self.assertNotIn("insights", changed)
        self.assertEqual(changed["coverage"]["points_decided"], 2)
        status = self.client.get(f"/api/status/{JOB}", headers=self.h["sam"]).json()
        self.assertEqual(status["profile"]["coverage"], changed["coverage"])
        history = self.client.get("/api/progress", headers=self.h["sam"]).json()
        self.assertEqual(history["matches"][0]["points_played"], 2)
        self.assertEqual(self.client.post(self.url, headers=self.h["coach"], json=body).status_code, 409)
        restore = dict(self.read("coach")["review_access"], rally_id=1, decision=None)
        self.assertEqual(self.client.post(self.url, headers=self.h["coach"], json=restore).status_code, 200)
        self.assertEqual(self.read()["players"], base["players"])
        self.assertIn("insights", self.read())
        self.assertEqual(self.path.read_bytes(), before)
        self.assertTrue(self.client.delete(f"/api/job/{JOB}", headers=self.h["alex"]).json()["deleted"])
        self.assertEqual(self.db.review(JOB), {})
        self.assertIsNone(self.db.owner(JOB))

    def test_same_revision_cannot_overwrite_a_teammate(self):
        access = self.read()["review_access"]
        def post(actor):
            body = dict(access, rally_id=1 if actor == "coach" else 2, decision=choice())
            return self.client.post(self.url, headers=self.h[actor], json=body).status_code
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(sorted(pool.map(post, ("coach", "alex"))), [200, 409])
        self.assertEqual(len(self.read()["review"]["reviewed"]), 1)


if __name__ == "__main__":
    unittest.main()
