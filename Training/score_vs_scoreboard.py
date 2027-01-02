"""Score one app run against the point winners read off the scoreboard (scoreboard_truth.py). No hand labels.

Rows become near/far from the row that starts on the near side (looked up once per video, in NEAR_AT_START)
and the changeover rule: ends switch after every game that leaves an odd number of games in the set, and
every 6 points of a tiebreak. Point k is the stretch between two score changes; the app's call for it is the
last rally there that the app awarded to someone. A rally counts by its middle frame. Videos that cut out
dead time still work: the board only moves when a point ends. A change that takes more than one point is not scored.

Prints: points, found (the app saw a rally), called (awarded someone), winner right, server right, extra
(awarded rallies beyond one per point, e.g. a missed first-serve fault counted as a point).

Usage: python Training/score_vs_scoreboard.py <vid> <run dir> [-v]
"""
import argparse, ast, sys
from pathlib import Path

import numpy as np
import pandas as pd

from scoreboard_truth import winner

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Code"))
import camera_steady  # noqa: E402
import rally_outcomes  # noqa: E402

APP_FPS = 30                            # the app's runs are rewritten at 30 fps
CUT_NEAR_S = 2.0                        # the board changes within this time of the cut to the next point's clip
NEAR_AT_START = {"bgrEcxcKY9w": 1, "f-p4e0gFAbc": 1, "mC3Bi_PkJp0": 1, "RjArlX0clok": 0, "UOIqirrhdAU": 0, "YSJCoAgrVcQ": 0,
                 "XQ0P5aH3Kes": 1, "TCiGekz3NIA": 1, "ZXs7vniJpKI": 0, "vYhlvjCenpM": 1, "swv1gRRUvMQ": 0, "zTlspiz7vRg": 1, "Xb0Y4lmUQIk": 1, "585n41Iksh0": 1, "vwCpyqR7FtY": 1, "YCRwTk-vIWs": 0, "6yZtZLDnrpA": 0,
                 "mAZ0_2fYReU_s1": 0, "mAZ0_2fYReU_s2": 1, "mAZ0_2fYReU_s3": 0, "lGhyuHr3yek": 0,
                 "VmAJb-1wqdE": 0, "Zi5lvqmDCoM_s1": 0,      # scoreboard row on the near side at the first point (checked by eye)
                 "5fTw6ytQS60": 0, "7xlUkHCd-gU": 1, "bls_gnuo6bQ": 0, "Nt-0qipdSfk": 0, "y5mLcMDKhA": 1,
                 "lTyVR5LnRr8": 1, "JjTnY3O61Jw": 1,          # ... and by who served (57 of 66 and 32 of 51 agree)
                 "hjDXclS8FCo": 0, "XD7pOGqj5AI": 1, "mqlqrA7Vk7Q": 0,
                 "oKb5BrB7vNg": 0, "YI9KjALM9q8": 1, "lUI09mQGEdA": 1, "5lNqTW9qFqs": 1, "JReOUveKesY": 0, "aICPp4iQeTY": 1,
                 "0u5BRSudJtI": 1, "iyczs3jqKec": 0, "alF6O0f2bQQ": 0, "etUS9dev46Y": 1, "faUO_tKt0-Y": 1, "kLTY9Z1RKzE": 1, "REWcyfgALq8": 1, "XS-0uLS-6T8": 1, "B0oW0iWp_3M": 0, "JHUURyOR69U": 1, "bV6nfOtSyaM": 1, "V5lBBy626Y4": 0, "VUU4yyIl064": 0,
                 "REWcyfgALq8_s2": 0, "alF6O0f2bQQ_s2": 1, "faUO_tKt0-Y_s2": 1, "B0oW0iWp_3M_s2": 1, "iyczs3jqKec_s2": 0, "vYhlvjCenpM_s2": 0,
                 "JHUURyOR69U_s2": 0, "etUS9dev46Y_s2": 0, "TCiGekz3NIA_s2": 0, "VUU4yyIl064_s2": 0, "0u5BRSudJtI_s2": 1}

# Read off the pictures by the players' clothes, for every match here and without looking at the app's calls (Dec 27):
TIEBREAK_ENDS = {"6yZtZLDnrpA": "after 1, then every 4", "XD7pOGqj5AI": "after 1, then every 4",
                 "hjDXclS8FCo": "never"}                                    # the others: every 6
FOLLOWS_UNTIL = {"oKb5BrB7vNg": 56, "5lNqTW9qFqs": 69}      # the last point before the scoreboard loses track of the play
SERVES_FIRST = {"bgrEcxcKY9w": 1, "f-p4e0gFAbc": 1, "mC3Bi_PkJp0": 0, "RjArlX0clok": 1, "UOIqirrhdAU": 0, "YSJCoAgrVcQ": 1,
                "XQ0P5aH3Kes": 0, "TCiGekz3NIA": 1, "ZXs7vniJpKI": 0, "vYhlvjCenpM": 1, "swv1gRRUvMQ": 1, "zTlspiz7vRg": 0, "Xb0Y4lmUQIk": 1,
                "0u5BRSudJtI": 0, "iyczs3jqKec": 1, "alF6O0f2bQQ": 1, "etUS9dev46Y": 0, "faUO_tKt0-Y": 1, "kLTY9Z1RKzE": 1, "REWcyfgALq8": 0, "XS-0uLS-6T8": 0, "B0oW0iWp_3M": 1, "JHUURyOR69U": 1, "bV6nfOtSyaM": 0, "V5lBBy626Y4": 0, "VUU4yyIl064": 0,
                "REWcyfgALq8_s2": 0, "alF6O0f2bQQ_s2": 1, "faUO_tKt0-Y_s2": 0, "B0oW0iWp_3M_s2": 1, "iyczs3jqKec_s2": 1, "vYhlvjCenpM_s2": 1,
                "JHUURyOR69U_s2": 0, "etUS9dev46Y_s2": 1, "TCiGekz3NIA_s2": 0, "VUU4yyIl064_s2": 0, "0u5BRSudJtI_s2": 1}                       # scoreboard row that serves the first point, where its serve dot does not follow the play


def load_truth(vid):
    """The scoreboard's points, as far as it follows the play."""
    truth = pd.read_csv(ROOT / "Training" / "score_truth" / f"{vid}.csv")
    truth = truth[truth.point <= FOLLOWS_UNTIL.get(vid, len(truth))].copy()
    one = [winner(ast.literal_eval(a), ast.literal_eval(b)) is not None for a, b in zip(truth.score_before, truth.score_after)]
    truth["winner_row"] = truth.winner_row.where(one)
    return truth


def point_ends(truth, cuts, fps):
    """The frame each point's clip ends at: the cut nearest to where the board changes, which can be a second away from it."""
    ends, cuts = truth.time_s.to_numpy(float) * fps, np.asarray(cuts, float)
    if not len(cuts):
        return ends.round().astype(int)
    nearest = cuts[np.abs(cuts[:, None] - ends).argmin(axis=0)]
    return np.where(np.abs(nearest - ends) <= CUT_NEAR_S * fps, nearest, ends).round().astype(int)


def _flips(a, b):
    """End switches between two scores: one after every game that leaves an odd total in its set. Counts every
    game that went by, so a video that skips games (1-3 straight to a 1-6 set) still lands on the right ends."""
    flips = 0
    for k in range(len(b[0])):
        start = int(a[0][k]) + int(a[2][k]) if k < len(a[0]) else 0
        end = int(b[0][k]) + int(b[2][k])
        flips += sum(t % 2 for t in range(start + 1, end + 1))
    return flips


def _switches(played, ends):
    """End switches in a tiebreak by the time this many points are played."""
    return {"never": 0, "after 1, then every 4": (played + 3) // 4}.get(ends, played // 6)


def sides(truth, vid):
    """near row for each point, from the changeover rule."""
    near, out, ends = NEAR_AT_START[vid], [], TIEBREAK_ENDS.get(vid)
    for r in truth.itertuples():
        out.append(near)
        a, b = ast.literal_eval(r.score_before), ast.literal_eval(r.score_after)
        if a[0] != b[0] or a[2] != b[2]:                                             # a game ended
            near ^= _flips(a, b) % 2
        elif a[0][-1] == a[2][-1] == "6" or {a[1], a[3], b[1], b[3]} - {"0", "15", "30", "40", "A"}:   # tiebreak point
            near ^= (_switches(int(b[1]) + int(b[3]), ends) - _switches(int(a[1]) + int(a[3]), ends)) % 2
    return out


def servers(truth, vid=None):
    """Row serving each point, from the tennis rule: it alternates every game (in a tiebreak after one point, then
    every two). Only the first server is read off the board, whose dot can stick (mAZ0_2fYReU_s3)."""
    turn = []
    for r in truth.itertuples():
        a = ast.literal_eval(r.score_before)
        games = sum(int(v) for v in a[0]) + sum(int(v) for v in a[2])
        points = [a[1], a[3]]
        tiebreak = a[0][-1] == a[2][-1] == "6" or set(points) - {"0", "15", "30", "40", "A"}
        played = sum(int(v) for v in points) if tiebreak else 0
        turn.append((games % 2) ^ ((played + 1) // 2 % 2))
    if vid in SERVES_FIRST:
        return [SERVES_FIRST[vid] ^ turn[0] ^ t for t in turn]
    k = truth.server_row.notna().to_numpy().argmax()
    return [int(truth.server_row.iloc[k]) ^ turn[k] ^ t for t in turn]


def _why(ev, rally):
    """Short reason the app left a point undecided: its reason plus how the rally's events end."""
    g = ev[ev.rally_id == rally.rally_id].sort_values("frame")
    tail = "-".join(e[0] for e in g.event_type.tolist()[-3:])
    last = g.iloc[-1] if len(g) else None
    inb = "" if last is None or "in_bounds" not in g or pd.isna(last.get("in_bounds")) else ("in" if last.in_bounds else "out")
    return f"{rally.reason}:{tail}:{inb}"


def _match(truth, out, ev, vid):
    near, serving = sides(truth, vid), servers(truth, vid)
    rows, prev = [], -1
    for i, p in enumerate(truth.itertuples()):
        if pd.isna(p.winner_row):          # unexplained jump (cut video): no point to score, but keep its ends
            prev = p.frame
            continue
        side = lambda row: "near" if row == near[i] else "far"
        inside = out[(out.mid > prev) & (out.mid <= p.frame)]
        called = inside[inside.called]
        call = called.iloc[-1] if len(called) else None
        rows.append({"point": p.point, "time_s": p.time_s, "truth": side(int(p.winner_row)),
                     "server": side(serving[i]),
                     "rallies": len(inside), "called": call is not None,
                     "app": None if call is None else call.winner, "rally": None if call is None else call.rally_id,
                     "app_server": None if not len(inside) else inside.iloc[-1].server,
                     "extra": max(0, len(called) - 1),
                     "why": None if call is not None or not len(inside) else _why(ev, inside.iloc[-1])})
        prev = p.frame
    return rows


def outcomes(run):
    """The app's rallies for one run, as the scorer uses them."""
    ev = pd.read_csv(Path(run) / "rally_events_resolved.csv")
    return ev, rally_outcomes.rally_outcomes(ev, fps=APP_FPS)


def evaluate(vid, ev, out, cuts=()):
    """One row per scoreboard point: truth, the app's call, and why it made none. cuts: where the video was cut, if known."""
    truth = load_truth(vid)
    truth["frame"] = point_ends(truth, cuts, APP_FPS)                # truth frames count the source's fps (often 60)
    out = out[~out.reason.isin(["no_hit_detected", "between_points"])].copy()
    out["mid"] = (out.start_frame + out.end_frame) / 2
    out["called"] = out.winner.isin(["near", "far"]) & out.loser.isin(["near", "far"])
    df = pd.DataFrame(_match(truth, out, ev, vid))
    df["right"] = df.app == df.truth
    return df


def report(name, df):
    n = len(df)
    pct = lambda k, m: f"{k}/{m} ({100 * k / m:.0f}%)" if m else "-"
    print(f"{name}: {n} points on the scoreboard")
    print("  found      ", pct(int((df.rallies > 0).sum()), n))
    print("  called     ", pct(int(df.called.sum()), n))
    print("  right/call ", pct(int(df.right.sum()), int(df.called.sum())))
    print("  server     ", pct(int((df.app_server == df.server).sum()), n))
    print("  extra      ", int(df.extra.sum()), "awarded rallies beyond one per point")
    print("  END-TO-END ", pct(int(df.right.sum()), n), "point winners")
    print("  undecided because:", df.why.dropna().str.split(":").str[:2].str.join(":").value_counts().head(8).to_dict())


def main():
    global APP_FPS
    ap = argparse.ArgumentParser()
    ap.add_argument("vid")
    ap.add_argument("run")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    if (video := Path(a.run).resolve().parent / "video_30fps_1080p.mp4").exists():
        APP_FPS = camera_steady.probe(video)[0]
    df = evaluate(a.vid, *outcomes(a.run))
    report(f"{a.vid} {Path(a.run).name}", df)
    if a.v:
        print(df.to_string(index=False))
    return df

if __name__ == "__main__":
    main()
