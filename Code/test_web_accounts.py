"""End-to-end checks of the web app's account routes, run locally without
Modal: the accounts store becomes a plain dict and job files go to a temp
folder. Needs fastapi + httpx (the project .venv has them).
Run: ..\\.venv\\Scripts\\python.exe test_web_accounts.py  (from Code/)"""

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Code"))
os.environ["APP_PASSCODE"] = "test-1234"

import modal  # noqa: E402

_store = {}
modal.Dict.from_name = staticmethod(lambda *a, **k: _store)

import modal_app  # noqa: E402
import accounts  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

accounts.PW_ROUNDS = 1000
tmp = tempfile.mkdtemp()
modal_app.JOBS_DIR = tmp
modal_app._job_paths.__globals__["JOBS_DIR"] = tmp
modal_app.volume = type("V", (), {"reload": lambda s: None, "commit": lambda s: None})()
modal_app._start_r2_puller = lambda job_id: None
modal_app._r2 = lambda: None

client = TestClient(modal_app.web_app.get_raw_f()())


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        raise SystemExit(1)


def form(path, data, **headers):
    return client.post(path, data=data, headers=headers)


def fake_report(job_id, net):
    d = Path(tmp) / job_id
    d.mkdir(parents=True, exist_ok=True)
    player = {"name": "P", "stats": {"points_played": 20, "points_won": 10, "points_lost": 10,
                                     "points_won_pct": 50.0, "serve": {}},
              "weaknesses": [{"id": "errors_net", "title": "Errors into the net", "points": net, "top": True}]}
    (d / "profile.json").write_text(json.dumps({"players": {"player_1": player, "player_2": player}}))


if __name__ == "__main__":
    team_form = {"team_name": "Varsity", "username": "coachk", "password": "secret123", "name": "Coach K"}
    r = form("/api/auth/create-team", team_form, **{"x-passcode": "wrong"})
    check(r.status_code == 401, "creating a team needs the app passcode")
    r = form("/api/auth/create-team", team_form, **{"x-passcode": "test-1234"})
    coach = r.json()["session"]
    code = client.get("/api/me", headers={"x-session": coach}).json()["team"]["code"]
    check(r.status_code == 200 and len(code) == 6, "coach signs up and sees the team code")

    rudra = form("/api/auth/join", {"code": code, "username": "rudra", "password": "password1"}).json()["session"]
    sam = form("/api/auth/join", {"code": code, "username": "sam", "password": "password2"}).json()["session"]
    check(bool(rudra and sam), "two players join with the code")
    r = form("/api/auth/create-team", {**team_form, "username": "sneaky"}, **{"x-session": rudra})
    check(r.status_code == 401, "a signed-in player can't create a team without the passcode")
    check(client.get("/api/me").json() == {"error": "passcode required"}, "no session, no passcode: locked")

    r = form("/api/upload/init", {"size": 100, "chunk_size": 50}, **{"x-session": rudra})
    job = r.json()["job_id"]
    check(r.status_code == 200, "a signed-in player can start an upload (no passcode)")
    fake_report(job, net=8)
    check(client.get(f"/api/profile/{job}", headers={"x-session": rudra}).status_code == 200, "uploader opens the report")
    check(client.get(f"/api/profile/{job}", headers={"x-session": sam}).status_code == 403, "teammate can't")
    check(client.get(f"/api/profile/{job}", headers={"x-session": coach}).status_code == 200, "coach can")
    check(client.delete(f"/api/job/{job}", headers={"x-session": sam}).status_code == 403, "teammate can't delete it")
    check(client.delete("/api/job/e0e0e0e0e0e0", headers={"x-session": sam}).status_code == 403, "nobody can delete the test site's example")
    # match video needs a sign-in that may see the report; the example's needs the passcode too (Dec 25)
    pw = {"x-passcode": "test-1234"}
    check(client.get(f"/api/watch/{job}", headers=pw).status_code == 403, "video: passcode alone isn't enough")
    check(client.get(f"/api/watch/{job}").json().get("signin"), "video: nobody signed in is asked to sign in")
    check(client.get(f"/api/watch/{job}", headers={"x-session": rudra}).status_code == 200, "video: the player can watch")
    check(client.get(f"/api/watch/{job}", headers={"x-session": coach}).status_code == 200, "video: their coach can watch")
    check(client.get(f"/api/watch/{job}", headers={"x-session": sam}).status_code == 403, "video: a teammate can't")
    check(client.get(f"/api/watch/{job}", headers={**pw, "x-session": sam}).status_code == 403, "video: a teammate can't, even with the passcode")
    import hashlib, hmac, time
    exp = int(time.time()) + 999
    for key in (b"test-1234", hmac.new(b"test-1234", b"watch-links", "sha256").digest()):
        sig = hmac.new(key, f"{job}:{exp}".encode(), hashlib.sha256).hexdigest()[:32]
        check(client.get(f"/media/watch/{job}?exp={exp}&sig={sig}").status_code == 403, "video: the passcode can't make a link")
    for route in (f"/api/watch/{job}", f"/api/profile/{job}"):
        check(client.get(route, headers={"host": "x/?"}).status_code == 403, "a made-up Host header doesn't skip the check")
    for who, status in ((pw, 403), ({"x-session": sam}, 403), ({"x-session": rudra}, 404)):      # 404: no video in this test
        check(client.get(f"/api/ball/{job}", headers=who).status_code == status, "ball positions: same rule")
    for route in ("watch", "ball"):
        example = f"/api/{route}/{modal_app.EXAMPLE_JOB_ID}"
        check(client.get(example).status_code == 401, f"{route}: the example's video isn't public")
        check(client.get(example, headers=pw).json().get("signin"), f"{route}: the example with the passcode alone asks to sign in")
        check(client.get(example, headers={"x-session": rudra}).status_code == 401, f"{route}: the example needs the passcode too")
        check(client.get(f"/api/{route}/{job}x", headers={"x-session": rudra}).status_code == 403, f"{route}: odd codes stay locked")

    # typing teammates' names adds the match to their progress (no "This is me" button)
    form(f"/api/names/{job}", {"player1_name": "RUDRA", "player2_name": "Sam"}, **{"x-session": rudra})
    check(client.get(f"/api/profile/{job}", headers={"x-session": sam}).status_code == 200,
          "named opponent on the team gets the match too")
    r2 = form("/api/upload/init", {"size": 100, "chunk_size": 50}, **{"x-session": rudra}).json()["job_id"]
    fake_report(r2, net=3)
    form(f"/api/names/{r2}", {"player1_name": "rudra", "player2_name": "Someone Else"}, **{"x-session": rudra})
    for c, day in zip(_store["jobs:rudra"], ("2026-11-01", "2026-11-08")):
        c["date"] = day
    check([c["slot"] for c in _store["jobs:rudra"]] == ["player_1", "player_1"] and len(_store["jobs:sam"]) == 1,
          "names match teammates; strangers ignored")
    form(f"/api/names/{job}", {"player1_name": "rudra", "player2_name": "Jo"}, **{"x-session": rudra})
    check(_store["jobs:sam"] == [], "renamed away: taken off sam's matches")
    prog = client.get("/api/progress", headers={"x-session": rudra}).json()
    check(prog["weaknesses"][0]["trend"] == "shrinking", "progress: net errors shrinking over two matches")
    form("/api/me/result", {"job_id": r2, "result": "win"}, **{"x-session": rudra})
    m = client.get("/api/progress", headers={"x-session": rudra}).json()["matches"][-1]
    check(m["result"] == "win" and m["result_from"] == "player" and m["points_won"] == 10, "player marks a win")
    check(client.get("/api/team/names", headers={"x-session": sam}).json()["names"] == ["rudra", "sam"],
          "teammate names offered at court marking")
    check(client.get("/api/progress?player=rudra", headers={"x-session": sam}).status_code == 403,
          "a teammate can't see someone else's progress")

    team = client.get("/api/team", headers={"x-session": coach}).json()
    rp = next(p for p in team["players"] if p["username"] == "rudra")
    check(rp["matches"] == 2 and rp["latest"]["top_fix"]["id"] == "errors_net", "coach team view: latest #1 fix")
    check(client.get("/api/team", headers={"x-session": rudra}).status_code == 403, "players have no team view")

    # a sign-in that ran out: the server says "signin" so the page can ask, while filming carries on
    old = {"x-session": "ran-out"}
    r = form("/api/record/init", {}, **old)
    check(r.status_code == 403 and r.json().get("signin"), "a sign-in that ran out can't start recording, and the page is told to ask")
    r = client.post(f"/api/record/{job}/finish", data={"pieces": 1, "size": 1, "segments": "[0]"}, headers=old)
    check(r.status_code == 403 and r.json().get("signin"), "a sign-in that ran out can't finish a recording, and the page is told to ask")
    # private reports (Nov 4): only a sign-in that may see the report opens it; the passcode opens nothing private
    r = client.get(f"/api/profile/{job}", headers=pw)
    check(r.status_code == 403 and r.json().get("signin"), "the passcode alone can't open a private report; the page asks to sign in")
    r = client.get(f"/api/profile/{job}")
    check(r.status_code == 403 and r.json().get("signin"), "nobody signed in can't open a private report")
    check(client.get(f"/api/profile/{job}", headers={**pw, "x-session": sam}).status_code == 403,
          "the passcode doesn't help another player open it")
    for route in (f"/api/status/{job}", f"/api/frame/{job}", f"/api/court-guess/{job}", f"/api/debug/{job}/match_data.csv"):
        check(client.get(route, headers=pw).status_code == 403, f"passcode alone: {route.split('/')[2]} is locked too")
    check(client.delete(f"/api/job/{job}", headers=pw).status_code == 403, "the passcode can't delete a report")
    check(form(f"/api/names/{job}", {"player1_name": "X"}, **pw).status_code == 403, "the passcode can't rename a report")
    check(client.get("/api/profile/nothex", headers=pw).status_code == 403, "odd report codes stay locked")
    for route, data in (("/api/upload/init", {"size": 100, "chunk_size": 50}), ("/api/record/init", {}),
                        ("/api/calibrate", {"job_id": job, "points_json": "[]"})):
        check(form(route, data, **pw).status_code == 403, f"{route}: a match has to start signed in")
    check(form("/api/calibrate", {"job_id": job, "points_json": "[]"}, **{"x-session": sam}).status_code == 403,
          "another player can't mark the court on this match")
    for ex in (modal_app.EXAMPLE_JOB_ID, modal_app.TEST_EXAMPLE_JOB_ID):
        fake_report(ex, net=2)
        check(client.get(f"/api/profile/{ex}").status_code == 200, "the example report stays public")
        check(client.get(f"/api/profile/{ex}", headers={"x-session": sam}).status_code == 200, "the example opens signed in too")
        check(form(f"/api/names/{ex}", {"player1_name": "X"}, **{"x-session": sam}).status_code == 403, "nobody signed in can rename the example")
    check(form("/api/auth/signin", {"username": "rudra", "password": "nope"}).status_code == 400, "wrong password")
    solo_form = {"username": "soloplayer", "password": "secret123", "name": "Mia Chen", "email": "mia@example.com"}
    check(form("/api/auth/solo", solo_form).status_code == 401, "solo sign-up needs the passcode")
    solo = form("/api/auth/solo", solo_form, **{"x-passcode": "test-1234"}).json()["session"]
    me = client.get("/api/me", headers={"x-session": solo}).json()
    check(me["user"]["team_id"] is None and "email" not in me["user"], "solo player signed in; email not sent to the page")
    check(client.get("/api/progress", headers={"x-session": solo}).status_code == 200, "solo player has a dashboard")
    check(client.get("/api/team/names", headers={"x-session": solo}).json()["names"] == ["Mia Chen"], "solo name offered at court marking")
    check(form("/api/me/join-team", {"code": "NOPE00"}, **{"x-session": solo}).status_code == 400, "wrong team code refused")
    check(form("/api/me/join-team", {"code": code}, **{"x-session": solo}).status_code == 200, "solo player joins a team later")

    # Security basics (Dec 5)
    r = client.get("/api/me", headers={"x-session": solo})
    check(r.headers.get("x-content-type-options") == "nosniff" and "max-age" in r.headers.get("strict-transport-security", "")
          and r.headers.get("cache-control") == "no-store", "security headers on API answers")
    check("frame-ancestors" in r.headers.get("content-security-policy", ""), "other sites can't frame the app")
    check(client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404, "no public API docs")
    codes = [form("/api/auth/signin", {"username": "mia", "password": "nope"}).status_code for _ in range(9)]
    check(codes[:8] == [400] * 8 and codes[8] == 429, "a username is paused after 8 wrong passwords")
    check(form("/api/auth/signin", {"username": "soloplayer", "password": "secret123"}).status_code == 200,
          "other players on the same network can still sign in")
    check(client.get("/api/me", headers={"x-session": solo}).status_code == 200, "signed-in players are never blocked")
    print("\nAll web account checks passed.")
