"""
evaluate_rally_outcomes.py -- score the pipeline's per-point outcomes (the
input to prioritization, i.e. the product's differentiator) against
ground_truth_points.csv from label_rally_outcomes.py.

Input: a rally_events_resolved.csv (player_side already near/far -- written
by modal_app.run_cpu_pipeline_remote / run_real_report.py). Outcomes are
recomputed with rally_outcomes.rally_outcomes() so this always measures
the current code.

Match attempts to predicted rallies once each, in order, by time alone. Label
each attempt with a unique point_id (the historical column name). For new
labels, include serve_number 1 or 2 and use ending first_fault (winner blank),
double_fault, net, out or winner. Legacy files infer faults for diagnostics.
Use --interval START END only for an exhaustively labeled range, including
dead time. Only such ranges can measure extra points.
Usage:
  python evaluate_rally_outcomes.py <rally_events_resolved.csv> [ground_truth_points.csv] [-v]
"""

import argparse
from pathlib import Path

import pandas as pd

import rally_outcomes

DEFAULT_GT = Path(__file__).resolve().parent.parent / "ground_truth_points.csv"
SLACK = 30
GT_SERVE_ONLY_MAX_FRAMES = 40   # labeled serve-only points are <= 22 frames; real rallies >= 48
ENDING_MAP = {"opponent_no_return": "winner"}   # opponent_error -> its error_type


def _pipeline_ending(row):
    if row["reason"] in ("opponent_error", "first_serve_fault", "serve_fault_unconfirmed"):
        return row["error_type"] if row["error_type"] in ("net", "long", "wide") else "unclassified"
    return ENDING_MAP.get(row["reason"])


def gt_first_serve_faults(gt, fps=None):
    """Which labeled rows are first-serve faults under two-serve rules
    (rally_outcomes.TWO_SERVES): a serve-only point lost by the server on a
    net/long/wide, with the same server serving the next labeled point
    within SECOND_SERVE_MAX_GAP_S -- unless it is itself the second serve."""
    fps = fps or rally_outcomes.config.TRACKER_FRAME_RATE
    max_gap = rally_outcomes.SECOND_SERVE_MAX_GAP_S * fps
    g = gt.sort_values("start_frame").reset_index(drop=True)
    fault = ((g["end_frame"] - g["start_frame"] <= GT_SERVE_ONLY_MAX_FRAMES)
             & g["ending"].isin(["net", "long", "wide"]) & (g["winner"] != g["server"]))
    first = pd.Series(False, index=g.index)
    pending = None
    for i in g.index:
        if fault[i]:
            if pending is not None and pending[0] == g.at[i, "server"] \
                    and g.at[i, "start_frame"] - pending[1] <= max_gap:
                pending = None
                continue
            if i + 1 in g.index and g.at[i + 1, "server"] == g.at[i, "server"] \
                    and g.at[i + 1, "start_frame"] - g.at[i, "end_frame"] <= max_gap:
                first[i] = True
                pending = (g.at[i, "server"], g.at[i, "end_frame"])
                continue
        pending = None
    return dict(zip(g["point_id"], first))


def _align(attempts, rallies):
    """Order-preserving one-to-one alignment. No outcomes used in matching."""
    n, m = len(attempts), len(rallies)
    # Lexicographic priority: matched attempts, overlap, endpoint proximity.
    prev = [(0, 0, 0)] * (m + 1)
    moves = [bytearray(m + 1) for _ in range(n + 1)]
    counts = [0] * n
    for i, p in enumerate(attempts, 1):
        row = [(0, 0, 0)]
        for j, r in enumerate(rallies, 1):
            best, move = (prev[j], 1) if prev[j] > row[-1] else (row[-1], 2)
            overlap = min(p.end_frame, r.end_frame) - max(p.start_frame, r.start_frame)
            if overlap >= -SLACK:
                counts[i-1] += 1
                matched, frames, distance = prev[j-1]
                pair = (matched+1, frames+overlap,
                        distance-abs(p.start_frame-r.start_frame)-abs(p.end_frame-r.end_frame))
                if pair > best:
                    best, move = pair, 3
            moves[i][j] = move
            row.append(best)
        prev = row
    matches = {}
    while n and m:
        move = moves[n][m]
        if move == 3:
            matches[n-1] = rallies[m-1]
        n -= int(move != 2)
        m -= int(move != 1)
    return matches, counts


def _ending(value):
    return "out" if value in ("wide", "long") else value


def _labels(gt):
    gt = gt.sort_values("start_frame").reset_index(drop=True)
    if gt.empty or gt.point_id.isna().any() or gt.point_id.duplicated().any():
        raise ValueError("Expected one unique point_id per serve attempt")
    if gt[["start_frame", "end_frame"]].isna().any().any() or (gt.end_frame < gt.start_frame).any():
        raise ValueError("Invalid annotation interval")
    if "check" in gt and not gt.check.fillna("").astype(str).str.strip().str.lower().eq("ok").all():
        raise ValueError("Unchecked serve attempts cannot be scored")
    if (gt.start_frame < 0).any() or (gt.start_frame <= gt.end_frame.shift()).any():
        raise ValueError("Serve attempts must have nonnegative frames and cannot overlap")
    explicit = "serve_number" in gt
    if explicit:
        if not gt.serve_number.isin([1, 2]).all():
            raise ValueError("Every serve_number must be 1 or 2")
        first = gt.ending.eq("first_fault")
        second = gt.serve_number.eq(2)
        if (first & (second | gt.winner.notna())).any():
            raise ValueError("A first fault awards no winner and requires serve_number 1")
        if not second.equals(first.shift(1, fill_value=False)) or (second & gt.server.ne(gt.server.shift())).any():
            raise ValueError("Each first fault needs a second serve from the same server")
        if (gt.ending.eq("double_fault") & (~second | gt.winner.eq(gt.server))).any():
            raise ValueError("A double fault awards the receiver the second serve")
    else:
        if gt.ending.isin(["first_fault", "double_fault"]).any():
            raise ValueError("Add serve_number for explicit fault labels")
        faults = gt_first_serve_faults(gt) if rally_outcomes.TWO_SERVES else {}
        first = gt.point_id.map(faults).eq(True)
    if not gt.server.isin(["near", "far"]).all() or not gt.winner[~first].isin(["near", "far"]).all():
        raise ValueError("Confirm server and completed-point winner before scoring")
    if not gt.ending.isin(["first_fault", "double_fault", "net", "long", "wide", "out", "winner", "other"]).all():
        raise ValueError("Unexpected point ending")
    return gt.assign(first_fault=first), explicit


def _decided(r):
    """Match the scoreboard even when only one side of an outcome was resolved."""
    return r is not None and {r.winner, r.loser} == {"near", "far"}


def score_outcomes(gt, out, interval=None):
    gt, explicit = _labels(gt)
    rallies = [] if out.empty else [
        r for r in out.sort_values("start_frame").itertuples()
        if r.reason not in ("no_hit_detected", "between_points")]
    if interval is not None:
        start, end = interval
        if start > gt.start_frame.min() or end < gt.end_frame.max():
            raise ValueError("Complete interval must contain all labels")
        rallies = [r for r in rallies if start <= r.start_frame <= end]
    attempts = list(gt.itertuples())
    matched, counts = _align(attempts, rallies)
    rows = []
    for i, p in enumerate(attempts):
        r = matched.get(i)
        decided = _decided(r)
        called_fault = r is not None and r.reason in ("first_serve_fault", "serve_fault_unconfirmed")
        ending = _ending(_pipeline_ending(r._asdict())) if r else None
        if explicit and decided and r.serve_fault and r.loser == r.server:
            ending = "double_fault"
        rows.append({
            "point": p.point_id, "frames": f"{p.start_frame}-{p.end_frame}",
            "gt_server": p.server, "gt_winner": p.winner, "gt_ending": _ending(p.ending),
            "found": r is not None and not called_fault, "n_rallies": counts[i],
            "rally": None if r is None else int(r.rally_id),
            "reason": None if r is None else r.reason, "server": None if r is None else r.server,
            "winner": r.winner if decided else None, "ending": ending,
            "decided": decided, "gt_first_fault": p.first_fault,
            "fault_ok": p.first_fault and r is not None and r.reason == "first_serve_fault",
            "winner_ok": not p.first_fault and decided and r.winner == p.winner,
            "ending_ok": not p.first_fault and decided and ending == _ending(p.ending),
            "server_ok": r is not None and r.server == p.server,
        })
    df = pd.DataFrame(rows)
    df.attrs["explicit_serves"] = explicit
    if interval is not None:
        awarded = {r.rally_id for r in rallies if _decided(r)}
        real = set(df.loc[~df.gt_first_fault & df.decided, "rally"])
        df.attrs.update(extra_points=len(awarded - real), awarded=len(awarded))
    return df


def evaluate(events_path, gt_path=DEFAULT_GT, verbose=False, interval=None, fps=None):
    ev = pd.read_csv(events_path)
    out = rally_outcomes.rally_outcomes(ev, fps=fps or rally_outcomes.config.TRACKER_FRAME_RATE)
    df = score_outcomes(pd.read_csv(gt_path), out, interval)
    points = df[~df.gt_first_fault]
    n = len(points)
    known = points.gt_ending != "other"

    def pct(a, b):
        return f"{a}/{b} ({100*a/b:.1f}%)" if b else "unmeasured"

    print(f"Rally outcomes vs {Path(gt_path).name} ({len(df)} attempts, {n} points)")
    if not df.attrs["explicit_serves"]:
        print("  DEVELOPMENT ONLY: first faults inferred. Double faults need explicit labels.")
    print("  first faults", pct(df.fault_ok.sum(), df.gt_first_fault.sum()))
    print("  found       ", pct(points.found.sum(), n))
    print("  decided     ", pct(points.decided.sum(), n))
    print("  winner OK   ", pct(points.winner_ok.sum(), points.decided.sum()), "among calls")
    print("  ending OK   " if df.attrs["explicit_serves"] else "  legacy endings (net/out/winner)",
          pct(points.ending_ok[known].sum(), known.sum()), f"({(~known).sum()} unknown truth)")
    print("  server OK   ", pct(points.server_ok.sum(), n))
    print("  END-TO-END  ", pct(points.winner_ok.sum(), n), "point winners")
    if interval is not None:
        print("  extra points", pct(df.attrs["extra_points"], df.attrs["awarded"]))
    else:
        print("  extra points unmeasured (no exhaustive interval supplied)")
    if verbose:
        print(df.to_string(index=False))
    return df
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events")
    ap.add_argument("gt", nargs="?", default=str(DEFAULT_GT))
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--interval", type=int, nargs=2, metavar=("START", "END"),
                    help="inclusive, exhaustively reviewed frame range")
    a = ap.parse_args()
    evaluate(a.events, a.gt, a.verbose, a.interval)
