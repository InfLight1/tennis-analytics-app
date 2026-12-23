"""Compare saved report headlines with an independent count of point losses.

Run: python Code/score_advice.py matches.csv
Use the score_test_set manifest with additional columns profile, target, full_review.
Profile is the corresponding saved profile.json, target is player_1 or player_2
(one player or team selected in advance per match), full_review must be yes.
Optional coach_useful (yes/no) and wrong_tips (nonnegative integer) must be
completed together after independent review.

The truth CSV needs checked serve attempts covering the entire report. Label
near_player at each attempt using the starting slots, plus serve_number and
ending_shot. Separate long from wide for fixes, both count as out for scoring.
Ties are reported explicitly. Missing evidence never earns a pass.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import pandas as pd

from evaluate_rally_outcomes import _labels


SLOTS = ("player_1", "player_2")
ENDINGS = {"winner": "opponent_winners", "net": "errors_net", "double_fault": "double_faults",
           "long": "errors_long", "wide": "errors_wide"}
BEATEN = ("opponent_at_net", "out_of_position", "opponent_winners")     # the report says why, a point label only "winner"


def human_counts(truth, target):
    """Independent of the app's tracking, side changes, scoring and recommendations."""
    if target not in SLOTS:
        raise ValueError("Select one player or team before reviewing the report")
    labels, explicit = _labels(truth)
    if not explicit or not {"check", "ending_shot", "near_player"} <= set(labels):
        raise ValueError("Advice requires explicit serves, checked shots and near_player")
    if not labels.near_player.isin(SLOTS).all():
        raise ValueError("Set near_player to the starting slot occupying the near end")
    if (labels.serve_number.eq(2) & labels.near_player.ne(labels.near_player.shift())).any():
        raise ValueError("Players cannot switch ends between first and second serves")
    pts = labels[~labels.first_fault]
    if not pts.ending.isin(ENDINGS).all() or pts.ending_shot.fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("Verify every ending shot and separate long from wide")
    counts, served = Counter(), 0
    for p in pts.itertuples():
        side = "near" if p.near_player == target else "far"
        served += int(p.server == side)
        if p.winner != side:
            on_return = p.server != side and (p.ending_shot == "return" or p.ending_shot == "serve" and p.ending == "winner")
            counts["missed_returns" if on_return else ENDINGS[p.ending]] += 1
    # The published sample rules require 2 occurrences and 4 opportunities.
    # A double fault has service points as opportunities, a missed return the points on return, other fixes use losses.
    losses = sum(counts.values())
    eligible = {k: n for k, n in counts.items()
                if n >= 2 and {"double_faults": served, "missed_returns": len(pts) - served}.get(k, losses) >= 4}
    leaders = sorted(k for k, n in eligible.items() if n == max(eligible.values()))
    return counts, leaders


def compare(truth, profile, target):
    if (profile.get("match") or {}).get("partial"):
        raise ValueError("Partial recordings cannot validate a full report")
    counts, leaders = human_counts(truth, target)
    patterns = profile["players"][target]["weaknesses"]
    ranked = sorted((x for x in patterns if x.get("tier") == "headline" and (x.get("top") or x["id"] in BEATEN)),
                    key=lambda x: x.get("rank", len(patterns)))
    points = Counter()
    for x in ranked:
        points["opponent_winners" if x["id"] in BEATEN else x["id"]] += int(x["points"])
    known = {k: n for k, n in points.items() if k != "errors_unclassified"} or points      # it ranks last in a report too
    predicted = [k for k, n in known.items() if n == max(known.values())]
    errors = {k: n - counts[k] for k, n in points.items()}
    return {"truth_top": leaders, "report_top": predicted,
            "top_ok": bool(leaders) and leaders == sorted(predicted),
            "count_errors": errors, "within_two": sum(abs(x) <= 2 for x in errors.values()),
            "n_fixes": len(errors), "missing": sorted(set(leaders)-set(errors))}


def score(manifest):
    path = Path(manifest)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No reports supplied")
    for field in ("match_id", "profile", "truth"):
        values = [r[field].strip() for r in rows]
        if not all(values) or len(set(values)) != len(values):
            raise ValueError(f"Missing or repeated {field}")
    results = []
    for row in rows:
        if row["full_review"].strip().lower() != "yes":
            raise ValueError(f"{row['match_id']}: confirm the whole report interval was reviewed")
        if row["role"] not in ("train", "test") or row["light"] not in ("day", "evening", "night"):
            raise ValueError("Provide role and lighting for each match")
        profile = json.loads((path.parent / row["profile"]).read_text(encoding="utf8"))
        result = compare(pd.read_csv(path.parent / row["truth"]), profile, row["target"])
        useful, wrong = row.get("coach_useful", "").strip().lower(), row.get("wrong_tips", "").strip()
        if (useful or wrong) and (useful not in ("yes", "no") or not wrong.isdecimal()):
            raise ValueError("Coach review requires yes/no and a wrong-tip count")
        result.update(match=row["match_id"], role=row["role"], light=row["light"],
                      target=row["target"], useful=useful == "yes" if useful else None,
                      wrong_tips=int(wrong) if wrong else None)
        results.append(result)
    return results


def summarize(results):
    n = len(results)
    right = sum(x["top_ok"] for x in results)
    within = sum(x["within_two"] for x in results)
    fixes = sum(x["n_fixes"] for x in results)
    reviews = [x for x in results if x["useful"] is not None]
    useful = sum(x["useful"] for x in reviews)
    wrong = sum(x["wrong_tips"] for x in reviews)
    return {"top": f"{right}/{n}", "counts": f"{within}/{fixes}" if fixes else "unmeasured",
            "coach": f"{useful}/{len(reviews)} useful, {wrong} wrong tips" if reviews else "unmeasured",
            "enough_reports": n >= 5, "all_coach_reviews": len(reviews) == n and n > 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    data = score(parser.parse_args().manifest)
    for r in data:
        print(json.dumps(r))
    for role in ("train", "test"):
        group = [r for r in data if r["role"] == role]
        if group:
            print(role, summarize(group))
            for light in ("day", "evening", "night"):
                subset = [r for r in group if r["light"] == light]
                print(" ", light, summarize(subset) if subset else "unmeasured")
