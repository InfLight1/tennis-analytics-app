"""Try point-calling rules on the development scoreboard matches only (never the exam ones).

Each variant takes (events, outcomes) for one run and returns new outcomes. Prints end-to-end point winners
per variant, summed over every development match that has a run under Training/exam_runs/<vid>/<tag>.

Usage: python Training/tune_outcomes.py [--tag v1]
"""
import argparse, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Training"))
from score_vs_scoreboard import evaluate, outcomes  # noqa: E402
from video_splits import SCOREBOARD  # noqa: E402
sys.path.insert(0, str(ROOT / "Code"))

import rally_outcomes  # noqa: E402

NET_X = rally_outcomes.NET_X


def side_by_position(ev, out):
    """Hits left on a raw track id (the side resolver never placed that player) take the side of the court the
    hit was measured on."""
    ev = ev.copy()
    raw = ev.event_type.eq("hit") & ev.player_side.astype(str).str.startswith("track_") & ev.table_x.notna()
    ev.loc[raw, "player_side"] = (ev.loc[raw, "table_x"] < NET_X).map({True: "near", False: "far"})
    return rally_outcomes.rally_outcomes(ev, fps=30)


def last_hitter(ev, out, wins):
    """An undecided rally that ends on a hit goes to (wins) or against (not wins) the last hitter."""
    out = out.copy()
    for i, r in out[out.reason.eq("ambiguous")].iterrows():
        g = ev[ev.rally_id == r.rally_id]
        hits = g[g.event_type.eq("hit") & g.player_side.isin(["near", "far"])]
        if len(hits):
            s = hits.sort_values("frame").player_side.iloc[-1]
            o = rally_outcomes.OTHER_SIDE[s]
            out.loc[i, ["winner", "loser"]] = [s, o] if wins else [o, s]
    return out


VARIANTS = {
    "v1 (live)": lambda ev, out: out,
    "sides by position": side_by_position,
    "undecided: last hitter loses": lambda ev, out: last_hitter(ev, out, False),
    "undecided: last hitter wins": lambda ev, out: last_hitter(ev, out, True),
    "sides + last hitter loses": lambda ev, out: last_hitter(ev, side_by_position(ev, out), False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    runs = {v: ROOT / "Training" / "exam_runs" / v / a.tag for v, split in SCOREBOARD.items() if split == "dev"}
    runs = {v: r for v, r in runs.items() if (r / "rally_events_resolved.csv").exists()}
    print("development runs:", ", ".join(runs) or "none")
    loaded = {v: outcomes(r) for v, r in runs.items()}
    for name, fn in VARIANTS.items():
        dfs = [evaluate(v, ev, fn(ev, out.copy())) for v, (ev, out) in loaded.items()]
        df = pd.concat(dfs) if dfs else pd.DataFrame(columns=["right", "called"])
        n, called, right = len(df), int(df.called.sum()), int(df.right.sum())
        print(f"  {name:28s} called {called:4d}/{n}  right {right:4d}/{called or 1} of calls  "
              f"END-TO-END {right}/{n} ({100 * right / max(n, 1):.0f}%)")


if __name__ == "__main__":
    main()
