"""
score_test_set.py -- one accuracy number over every labeled match, split
into matches used for tuning ("train") and matches the app has never been
tuned on ("test"). Test scores still require independent courts and a complete sample.

Manifest (CSV, one row per match):
  match_id,date,role,type,court,spot,events,truth,light,review_start,review_end
  m01,2026-11-01,train,singles,Home courts,fence-high,m01/rally_events_resolved.csv,m01/points.csv,day,0,15000
Paths are relative to the manifest's folder. role = train | test.
type = singles | doubles. Truth files are ground_truth_points.csv format;
a truth file with a "check" column must have every row checked. Only supply
review_start/review_end for exhaustively reviewed intervals. Legacy labels
without serve_number are development-only. No script verifies court provenance.

Usage:
  python score_test_set.py <matches.csv> [-v]
"""

import argparse
import contextlib
import io
from pathlib import Path

import pandas as pd

from evaluate_rally_outcomes import evaluate


def tracked_points(labels):
    """Independent human assessment of this run's overlay, never inferred from hits."""
    if "tracked" not in labels or "serve_number" not in labels:
        return None
    labels = labels.sort_values("start_frame")
    checks = labels.tracked.fillna("").astype(str).str.strip().str.lower()
    if not checks.isin(["", "yes", "no"]).all():
        raise ValueError("Use yes/no or leave tracked blank for an unreviewed attempt")
    if checks.eq("").any():
        return None
    ok = checks.eq("yes")
    whole = ok & (labels.serve_number.ne(2) | ok.shift(fill_value=False))
    return int(whole[labels.ending.ne("first_fault")].sum())


def review_status(labels, test):
    if test:
        if not {"check", "serve_number", "ending_shot"} <= set(labels):
            raise ValueError("Test truth needs explicit serves, checked rows and ending shots")
        if labels.ending.eq("other").any() or labels.ending_shot.fillna("").astype(str).str.strip().eq("").any():
            raise ValueError("Confirm every ending and ending shot before test scoring")
    checked = "check" not in labels or labels.check.fillna("").astype(str).str.strip().str.lower().eq("ok").all()
    if test and not checked:
        raise ValueError("Incomplete test labels cannot be dropped from the sample")
    return checked


def score(manifest, verbose=False):
    base = Path(manifest).resolve().parent
    m = pd.read_csv(manifest)
    if m[["match_id", "role", "type", "court", "truth", "events"]].isna().any().any():
        raise ValueError("Missing match metadata")
    if not m.type.isin(["singles", "doubles"]).all():
        raise ValueError("Expected singles or doubles")
    for key in ("match_id", "truth", "events"):
        ids = m[key].astype(str).str.strip()
        if key != "match_id":
            ids = ids.map(lambda p: (base / p).resolve())
        if ids.duplicated().any():
            raise ValueError(f"Repeated {key} would double-count evidence")
    if not m.role.isin(["train", "test"]).all():
        raise ValueError("Expected train or test role")
    courts = m.court.astype(str).str.strip().str.casefold()
    if courts.eq("").any() or set(courts[m.role == "train"]) & set(courts[m.role == "test"]):
        raise ValueError("A test court is also marked as a training court")
    rows = []
    for r in m.itertuples():
        truth = base / r.truth
        labels = pd.read_csv(truth)
        if not review_status(labels, r.role == "test"):
            print(f"  {r.match_id}: SKIPPED, labels not fully checked yet")
            continue
        limits = [getattr(r, key, None) for key in ("review_start", "review_end")]
        if any(pd.isna(x) for x in limits) and not all(pd.isna(x) for x in limits):
            raise ValueError(f"{r.match_id}: both review boundaries are required")
        interval = None if pd.isna(limits[0]) else tuple(map(int, limits))
        quiet = io.StringIO()
        with contextlib.redirect_stdout(quiet):
            df = evaluate(base / r.events, truth, interval=interval)
        if verbose:
            print(quiet.getvalue())
        pts = df[~df.gt_first_fault]
        explicit = df.attrs["explicit_serves"]
        light = getattr(r, "light", "unknown")
        if r.role == "test" and (not explicit or light not in ("day", "evening", "night")):
            raise ValueError(f"{r.match_id}: test results require explicit serves and light")
        rows.append({"match": r.match_id, "role": r.role, "type": r.type, "court": r.court,
                     "spot": r.spot, "light": light, "right": int(pts.winner_ok.sum()),
                     "points": len(pts), "tracked": tracked_points(labels), "found": int(pts.found.sum()),
                     "ending_right": int(pts.ending_ok.sum()) if explicit else None,
                     "known_endings": int(pts.gt_ending.ne("other").sum()) if explicit else None,
                     "extras": df.attrs.get("extra_points"), "awarded": df.attrs.get("awarded")})
    res = pd.DataFrame(rows)
    if res.empty:
        print("No checked matches yet.")
        return res
    res["pct"] = (100 * res["right"] / res["points"]).round(2)
    print(res.to_string(index=False))
    print()
    for (role, light), g in res.groupby(["role", "light"], dropna=False):
        print(f"{role.upper()} {light} ({len(g)} matches)")
        for label, num, den, threshold in [
            ("players", "tracked", "points", 95),
            ("found", "found", "points", 90), ("winner", "right", "points", 90),
            ("ending", "ending_right", "known_endings", 80), ("extra", "extras", "awarded", 5)
        ]:
            if g[[num, den]].isna().any().any() or not g[den].sum():
                print(f"  {label}: unmeasured")
                continue
            a, b = int(g[num].sum()), int(g[den].sum())
            meets = 100*a < threshold*b if label == "extra" else 100*a >= threshold*b
            print(f"  {label}: {a}/{b} ({100*a/b:.2f}%) {'within threshold' if meets else 'outside threshold'}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    score(a.manifest, a.verbose)
