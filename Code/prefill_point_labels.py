"""
prefill_point_labels.py -- a first draft of a match's point labels, written
from what the app called, so labeling a new match means CHECKING rows
instead of stepping through every frame.

Input: the job's rally_events_resolved.csv (download it with
  curl -H "X-Session: <session>" <url>/api/debug/<job>/rally_events_resolved.csv).
Output: a CSV with one row per serve attempt and a unique attempt ID.
Confirm serve_number, ending and ending_shot. First faults have no winner.
Add missing points, remove feeds, and verify the time between rows.
  video_time  where the point starts in the video (m:ss), to jump there
  check       write "ok" only after correcting and confirming the entire row
  tracked     after labels are frozen, review the player overlay for this run
              yes if both sides (both teams for doubles) stay correctly assigned
              for the full attempt, no for a swap or dropout, blank if unreviewed

The draft is the APP'S guess. Never score the app against an unchecked
draft: score_test_set.py refuses files that still have empty check cells.

Usage:
  python prefill_point_labels.py <rally_events_resolved.csv> <out.csv> [--fps 30]
"""

import argparse

import pandas as pd

import rally_outcomes
from evaluate_rally_outcomes import _pipeline_ending

FIELDS = ["point_id", "start_frame", "end_frame", "server", "winner", "ending", "serve_number",
          "ending_shot", "near_player", "video_time", "check", "tracked"]


def _mmss(frame, fps):
    s = int(frame / fps)
    return f"{s // 60}:{s % 60:02d}"


def prefill(events_path, fps):
    ev = pd.read_csv(events_path)
    out = rally_outcomes.rally_outcomes(ev)
    spans = ev.groupby("rally_id").agg(start=("frame", "min"), end=("frame", "max")).reset_index()
    out = out.merge(spans, on="rally_id").sort_values("start")
    out = out[~out["reason"].isin(["no_hit_detected", "between_points"])]

    rows = []
    pending = None
    for i, r in enumerate(out.itertuples(), start=1):
        ending = _pipeline_ending(r._asdict())
        winner = r.winner if r.winner in ("near", "far") else ""
        number = 2 if pending and pending == r.server else 1
        pending = None
        if r.reason == "first_serve_fault":
            ending, pending = "first_fault", r.server
        elif r.reason == "serve_fault_unconfirmed":
            ending, number = "other", ""
        elif r.serve_fault and winner:
            ending = "double_fault"
        rows.append({
            "point_id": i, "start_frame": int(r.start), "end_frame": int(r.end),
            "server": r.server if r.server in ("near", "far") else "",
            "winner": winner,
            "ending": ending if ending in ("winner", "net", "long", "wide", "first_fault", "double_fault") else "other",
            "serve_number": number, "ending_shot": "", "near_player": "",
            "video_time": _mmss(r.start, fps), "check": "", "tracked": "",
        })
    return pd.DataFrame(rows, columns=FIELDS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events")
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    df = prefill(a.events, a.fps)
    df.to_csv(a.out, index=False, mode="x")
    blanks = int(((df["winner"] == "") & (df.ending != "first_fault")).sum())
    print(f"{len(df)} attempts, {blanks} unresolved. Review every row and gap. Leave first-fault winners blank.")
