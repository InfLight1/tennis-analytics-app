"""Checks for accounts.py and progress.py (no server, no Modal).
Run: python test_accounts_progress.py"""

import accounts
import progress

accounts.PW_ROUNDS = 1000   # fast for tests


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        raise SystemExit(1)


def raises(fn):
    try:
        fn()
    except accounts.AccountError:
        return True
    return False


def test_accounts():
    clock = [1000.0]
    a = accounts.Accounts({}, now=lambda: clock[0])
    coach, team = a.create_team("Varsity", "coachk", "secret123", "Coach K")
    check(coach["role"] == "coach" and len(team["code"]) == 6, "coach creates a team with a 6-letter code")
    p1 = a.join_team(team["code"].lower(), "Rudra", "password1", "Rudra")
    p2 = a.join_team(team["code"], "sam", "password2", "Sam")
    check(p1["username"] == "rudra" and a.team(team["id"])["players"] == ["rudra", "sam"], "players join by code")
    check(raises(lambda: a.join_team("ZZZZZZ", "x1y", "password", "X")), "wrong team code refused")
    check(raises(lambda: a.join_team(team["code"], "sam", "password3", "Sam")), "taken username refused")
    check(raises(lambda: a.join_team(team["code"], "short", "pw", "S")), "short password refused")
    check("pw" not in accounts.public_user(p1), "password hash never sent to the page")

    tok = a.sign_in("RUDRA", "password1")
    check(a.session_user(tok)["username"] == "rudra", "sign in works, username not case-sensitive")
    check(raises(lambda: a.sign_in("rudra", "nope")), "wrong password refused")
    check(raises(lambda: a.sign_in("ghost", "password1")), "unknown user refused")
    clock[0] += accounts.SESSION_DAYS * 86400 + 1
    check(a.session_user(tok) is None, "session expires")

    a.set_owner("job1", "rudra")
    a.claim("rudra", "job1", "player_1", "2026-11-01")
    a.claim("sam", "job2", "player_2", "2026-11-01")
    other_coach, _ = a.create_team("Other", "coachz", "secret123", "Coach Z")
    check(a.can_see(p1, "job1") and not a.can_see(p2, "job1"), "players see only their own reports")
    check(a.can_see(coach, "job1") and a.can_see(coach, "job2"), "coach sees the team's reports")
    check(not a.can_see(other_coach, "job1"), "another team's coach can't")
    check(a.can_change(coach, "job1") and not a.can_change(p2, "job1"), "only uploader or coach can delete")

    solo = a.solo_signup("soloplayer", "password3", "Mia Chen", "Mia@Example.com")
    check(solo["team_id"] is None and solo["email"] == "mia@example.com", "solo player: no team, optional email kept")
    check("email" not in accounts.public_user(solo), "a solo player's email never reaches a page")
    check(raises(lambda: a.solo_signup("solo2", "password3", "X", "not-an-email")), "a bad email is refused")
    check("email" not in a.solo_signup("solo3", "password3", "No Email"), "email is optional")
    a.set_owner("job9", "soloplayer")
    check(a.auto_claim("job9", {"player_1": "Mia", "player_2": "Rival"}) == {"player_1": "soloplayer"}, "a solo player's own name adds the match")
    check(a.can_see(solo, "job9") and not a.can_see(coach, "job9"), "no coach sees a solo player's report")
    a.add_to_team("soloplayer", team["code"])
    check(a.can_see(coach, "job9") and a.claims("soloplayer"), "joining a team later brings the matches along")
    check(raises(lambda: a.add_to_team("soloplayer", team["code"])), "can't join a second team")
    a.join_team(team["code"], "sam2", "password2", "Sam Lee")
    a.join_team(team["code"], "jo1", "password2", "Jo Park")
    check(a.match_names(team["id"], {"player_1": "rudra", "player_2": "jo"}) == {"player_1": "rudra", "player_2": "jo1"},
          "names match username or a unique first name")
    check(a.match_names(team["id"], {"player_1": "sam lee", "player_2": "Stranger"}) == {"player_1": "sam2"},
          "full name matches; strangers don't")
    check(a.match_names(team["id"], {"player_1": "Rudra", "player_2": "rudra"}) == {"player_1": "rudra"},
          "one player is never both sides")
    a.set_owner("job9", "rudra")
    a.auto_claim("job9", {"player_1": "Jo", "player_2": "Rudra"}, "2026-11-20")
    check(any(j["job_id"] == "job9" and j["slot"] == "player_2" for j in a.claims("rudra"))
          and a.can_see(a.user("jo1"), "job9"), "auto-claim: both named teammates get the match")
    a.set_result("jo1", "job9", "win")
    a.auto_claim("job9", {"player_1": "Jo", "player_2": "Someone"})
    check(not any(j["job_id"] == "job9" for j in a.claims("rudra"))
          and a.claims("jo1")[-1]["result"] == "win", "rename takes it off; a kept player's result stays")

    a.reset_password(coach, "sam", "newpass99")
    check(bool(a.sign_in("sam", "newpass99")), "coach resets a player's password")
    check(raises(lambda: a.reset_password(other_coach, "sam", "hackhack1")), "not for other teams' players")


def _pl(net, beaten, played, fsi=50.0):
    return {"stats": {"points_played": played, "points_won_pct": 50.0,
                      "serve": {"first_serve_in_pct": fsi, "second_serve_in_pct": 80.0, "double_faults": 1}},
            "weaknesses": [w for w in (
                {"id": "errors_net", "title": "Errors into the net", "points": net, "top": True},
                {"id": "opponent_winners", "title": "Beaten", "points": beaten, "top": False}) if w["points"]]}


def test_delete_account():
    a = accounts.Accounts({})
    coach, team = a.create_team("Varsity", "coach1", "password1", "Coach")
    a.join_team(team["code"], "ana", "password1", "Ana")
    a.join_team(team["code"], "ben", "password1", "Ben")
    a.solo_signup("solo", "password1", "Solo")
    for job, owner in (("job_alone", "ana"), ("job_shared", "ana"), ("job_bens", "ben"), ("job_solo", "solo")):
        a.set_owner(job, owner)
    a.claim("ana", "job_alone", "player_1")
    a.claim("ana", "job_shared", "player_1")
    a.claim("ben", "job_shared", "player_2")
    a.claim("ana", "job_bens", "player_2")
    a.add_push_token("ana", "tok1")
    token = a.sign_in("ana", "password1")

    check(sorted(a.people_on("job_shared")) == ["ana", "ben"], "alerts go to the person filming and teammates in the match")
    check(a.push_tokens(a.people_on("job_alone")) == ["tok1"], "alerts find the phone")
    check(a.jobs_lost_with("ana") == ["job_alone"], "a match with a teammate in it isn't lost")
    check(a.delete_user("ana") == ["job_alone"], "deleting returns the reports to remove")
    check(a.user("ana") is None and a.session_user(token) is None, "the account and its sign-in are gone")
    check(a.owner("job_alone") is None, "the removed report has no owner left")
    check(a.owner("job_shared") == "ben", "a shared match passes to the teammate")
    check(a.owner("job_bens") == "ben", "a teammate's own report is untouched")
    check("ana" not in a.team(team["id"])["players"], "they leave the team")
    check(a.claims("ana") == [] and a.push_tokens(["ana"]) == [], "their matches and phones are forgotten")
    check(a.delete_user("solo") == ["job_solo"], "a solo player's reports go too")
    a.delete_user("coach1")
    check(a.team(team["id"])["players"] == ["ben"], "players stay when their coach leaves")


def test_progress():
    r = progress.build([
        {"job_id": "b", "date": "2026-11-08", "player": _pl(net=3, beaten=4, played=20)},
        {"job_id": "a", "date": "2026-11-01", "player": _pl(net=8, beaten=4, played=20)},
        {"job_id": "c", "date": "2026-11-15", "player": _pl(net=2, beaten=0, played=4)},
    ])
    check([m["job_id"] for m in r["matches"]] == ["a", "b", "c"], "matches sorted oldest first")
    net = next(w for w in r["weaknesses"] if w["id"] == "errors_net")
    check(net["rates"] == [4.0, 1.5] and net["trend"] == "shrinking", "net errors per 10 points shrink 4.0 -> 1.5")
    beaten = next(w for w in r["weaknesses"] if w["id"] == "opponent_winners")
    check(beaten["trend"] == "about the same", "same rate = about the same")
    check(not r["matches"][2]["enough"], "a 4-point match is too small to count in trends")
    check(r["focus"]["id"] == "errors_net", "focus = the latest full match's #1 fix, like its report")
    tips = {"errors_net": {"headline": "Clear the net", "practice_drill": "Aim 1 m over the tape", "other": "x"}}
    r = progress.build([{"job_id": "a", "date": "2026-11-01", "player": _pl(8, 4, 20)},
                        {"job_id": "b", "date": "2026-11-08", "player": _pl(3, 4, 20), "advice": tips}])
    fx = r["fixes"]
    check(len(fx) == 1 and fx[0]["id"] == "errors_net" and fx[0]["job_id"] == "b", "fixes come from the latest report")
    check(fx[0]["advice"] == {"headline": "Clear the net", "practice_drill": "Aim 1 m over the tape"}
          and fx[0]["trend"] == "shrinking", "each fix carries its drill/tactic and trend")
    tf = progress.team_focus([
        {"name": "A", "fixes": [{"id": "errors_net", "title": "Net", "points": 3, "advice": {"practice_drill": "drill A"}},
                                {"id": "double_faults", "title": "DF", "points": 9}]},
        {"name": "B", "fixes": [{"id": "errors_net", "title": "Net", "points": 5, "advice": {"practice_drill": "drill B"}}]},
    ])
    check(tf[0]["id"] == "errors_net" and tf[0]["players"] == ["A", "B"] and tf[0]["points"] == 8,
          "team focus: the problem most players share comes first")
    check(tf[0]["drill"] == "drill B", "team drill = the one written for whoever lost most to it")
    finished = {"score": {"completed_sets": [[4, 6], [6, 3]], "match_winner": "player_2"}}
    pl = _pl(8, 4, 20) | {"strengths": [{"id": "winners", "title": "Winners", "detail": "3 of 10", "points": 3, "top": True}]}
    r = progress.build([{"job_id": "a", "date": "2026-11-01", "player": pl, "slot": "player_2", "match": finished},
                        {"job_id": "b", "date": "2026-11-08", "player": pl, "slot": "player_1", "result": "loss"},
                        {"job_id": "c", "date": "2026-11-09", "player": pl, "slot": "player_1"}])
    a, b, c = r["matches"]
    check(a["result"] == "win" and a["result_from"] == "app" and a["sets"] == ["6-4", "3-6"],
          "finished match: win and set scores from the player's side")
    doubles = progress.build([{"job_id": "d", "date": "2026-11-10", "player": pl, "slot": "player_2",
                               "match": finished | {"type": "doubles"}}])["matches"][0]
    check(doubles["result"] is None and doubles["sets"] == [], "doubles: no win or sets from a score that can't be trusted")
    check(b["result"] == "loss" and b["result_from"] == "player" and c["result"] is None,
          "player's own result; no points and no score stays blank")
    more = _pl(8, 4, 20)
    more["stats"] |= {"points_won": 12, "points_lost": 8}
    tie = _pl(8, 4, 20)
    tie["stats"] |= {"points_won": 10, "points_lost": 10}
    d, e = progress.build([{"job_id": "d", "date": "2026-11-01", "player": more, "slot": "player_1"},
                           {"job_id": "e", "date": "2026-11-02", "player": tie, "slot": "player_1"}])["matches"]
    check(d["result"] == "win" and d["result_from"] == "points" and e["result"] is None,
          "more points won = win; a tie stays blank")
    check(r["strengths"][0]["title"] == "Winners", "what went well = latest report's strengths")
    ts = progress.team_strengths([{"name": "A", "strengths": r["strengths"]}, {"name": "B", "strengths": r["strengths"]}])
    check(ts[0]["players"] == ["A", "B"], "team strengths pooled by player count")
    old, new = _pl(0, 8, 20), _pl(0, 2, 20)
    old["stats"]["lost_by"], new["stats"]["lost_by"] = {"beaten_by": None}, {"beaten_by": {"opponent_at_net": 6}, "missed_returns": 0}
    new["weaknesses"].append({"id": "opponent_at_net", "title": "Net", "points": 6, "top": True})
    since = progress.build([{"job_id": "a", "date": "2026-11-01", "player": old}, {"job_id": "b", "date": "2026-11-02", "player": new}])
    check({w["id"]: w["rates"][0] for w in since["weaknesses"]} == {"opponent_at_net": None, "opponent_winners": None},
          "an older report that could not tell the reason is not counted as 0")
    check(since["focus"]["why"].endswith("match."), "no trend from a report that could not tell")
    old, new = _pl(0, 2, 20), _pl(0, 2, 20)
    new["stats"]["lost_by"] = {**new["stats"].get("lost_by", {}), "unseen": 3}
    new["weaknesses"].append({"id": "double_faults", "title": "DF", "points": 2, "top": True})
    since = progress.build([{"job_id": "a", "date": "2026-11-01", "player": old}, {"job_id": "b", "date": "2026-11-02", "player": new}])
    check(next(w for w in since["weaknesses"] if w["id"] == "double_faults")["rates"][0] is None,
          "double faults: older reports counted serves of points nobody saw")
    one = progress.build([{"job_id": "a", "date": "2026-11-01", "player": _pl(8, 4, 20)}])
    check(one["weaknesses"][0]["trend"] == "not enough yet", "one match: no trend claimed")
    check(progress.build([])["focus"] is None, "no matches: no focus")
    partial = {"job_id": "broken", "date": "2026-11-04", "match": {"partial": True}, "player": more}
    summary = progress.build([partial])
    latest = summary["matches"][0]
    check(latest["partial"] and not latest["enough"] and not latest["result"] and not latest["top_fix"]
          and not summary["fixes"] and not summary["weaknesses"] and not summary["focus"],
          "incomplete recording stays visible without changing the practice plan or assigning a win")
    check(progress.build([{**partial, "result": "loss"}])["matches"][0]["result"] == "loss",
          "player can still record their own result for a partial match")


if __name__ == "__main__":
    test_accounts()
    test_delete_account()
    test_delete_account()
    test_progress()
    print("\nAll account and progress checks passed.")
