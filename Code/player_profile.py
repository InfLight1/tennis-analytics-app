"""
player_profile.py -- per-player analysis for the report page and the LLM
suggestion layer (Week 2 #7/#8/#9, 2026-09-30).

One consistent source of truth per player: every number is counted from
POINT outcomes (rally_outcomes.rally_outcomes) mapped to player_1/player_2
with the same end-swap logic as scoring.score_match_near_far, so a
percentage can't exceed its own denominator (the legacy
prioritization/report mixed shot-level error counts with point-level
losses: "133% of lost points").

Output per player:
  - results: points won/lost, how they were won and lost
  - serve / return: first-serve %, double faults, aces, points won
  - rally length: points won/lost in short / medium / long rallies
  - shot mix + court position (volley share, depth behind the baseline)
  - strengths and weaknesses: ranked patterns with points gained/lost and a
    sample size; patterns below the minimum sample are kept but marked
    low_sample and never ranked
  - playstyle: tags + one sentence, derived from the numbers above

Usage (from Code/):
  python player_profile.py <rally_events_resolved.csv> [--match match_data.csv]
                           [--names "Alex,Sam"] [--out profile.json]
"""

import argparse
import json

import numpy as np
import pandas as pd

import config
import rally_outcomes
import score_reader
import scoring
from point_rules import NOT_SEEN

COURT_W = config.TABLE_W
NET_X = config.NET_POSITION_OFFSET
SERVICE_LINE = config.SERVICE_LINE_OFFSET_FROM_BASELINE
SHORT_MAX = config.RALLY_LENGTH_SHORT_MAX_HITS      # <= 4 shots
LONG_MIN = config.RALLY_LENGTH_LONG_MIN_HITS        # >= 9 shots
PLAYERS = ("player_1", "player_2")

# A pattern is only ranked when it happened at least MIN_OCCURRENCES times
# out of at least MIN_SAMPLE chances. Below that it's an anecdote, not a
# pattern -- shown as "not enough data yet", never as a headline.
MIN_OCCURRENCES = 2
MIN_SAMPLE = 4
TOP_N = 3
RETURN_SHOTS = 2            # a point the receiver lost within this many shots ended on the return
OUT_OF_REACH_CM = 300.0     # a ball passing this far from the player's last contact is lost twice as often as a closer one
SPOT_KNOWN_CM = 200.0       # a landing spot less certain than this (one sigma) can't tell how far away the ball was
FIXES = 2                   # version of the fix list; a saved report made with an older one is counted again (point_review)
OUT_OF = {"double_faults": "service points", "serve_points": "service points", "missed_returns": "return points",
          "return_points": "return points", "first_serve_pct": "first serves", "rally_short": "short points",
          "rally_long": "long rallies"}      # what a pattern is counted out of, when not all points lost or won

ERROR_WORDS = {"net": "into the net", "long": "long (past the baseline)",
               "wide": "wide (outside the sideline)", "unclassified": "out (direction unclear)"}


def _pct(a, b):
    return None if not b else round(100.0 * a / b, 1)


def _player_maps(per_point_df):
    """rally_id -> {"near": player, "far": player} from scoring's end-swap logic."""
    return {int(r.rally_id): {"near": r.near_player, "far": r.far_player}
            for r in per_point_df.itertuples()}


def _hitter_depths(events, match_df, side_maps):
    """Per player, the hitter's distance behind their own baseline (cm,
    negative = inside the court) at each hit, from the player's tracked
    foot position. Returns {player: [depth_cm, ...]}."""
    out = {p: [] for p in PLAYERS}
    if match_df is None:
        return out
    pl = match_df[(match_df["type"] == "player") & match_df["table_x"].notna()]
    by_frame = {f: g for f, g in pl.groupby("frame")}
    for e in events[events["event_type"] == "hit"].itertuples():
        side = e.player_side
        if side != "near":
            # Far-end foot positions are too imprecise to report (one pixel
            # is 5-10 cm there; 09-30 run put a player 3.4 m behind the
            # baseline who wasn't). Use near-end hits only.
            continue
        player = side_maps.get(int(e.rally_id), {}).get(side)
        g = by_frame.get(int(e.frame))
        if player is None or g is None:
            continue
        half = g[g["table_x"] < NET_X] if side == "near" else g[g["table_x"] >= NET_X]
        if len(half) == 0:
            continue
        x = float(half["table_x"].median())
        out[player].append(-x if side == "near" else x - COURT_W)
    return out


def _beaten_by(events, doubles=False):
    """{rally_id: "opponent_at_net" | "out_of_position"}: what made the last shot hard to get back, when the tracking
    shows it. At the net: hit from inside the service line. Out of position: it passed the other player's baseline
    far from where they last hit (singles only: in doubles the partner covers that ground)."""
    out = {}
    for rid, g in events.groupby("rally_id"):
        hits = g[(g["event_type"] == "hit") & g["player_side"].isin(["near", "far"]) & g["table_x"].notna()]
        if len(hits) < 2:
            continue
        shot = hits.iloc[-1]
        depth = shot.table_x if shot.player_side == "near" else COURT_W - shot.table_x
        if depth >= SERVICE_LINE:
            out[int(rid)] = "opponent_at_net"
            continue
        mine = hits[hits["player_side"] != shot.player_side]
        lands = g[(g["event_type"] == "bounce") & (g["frame"] > shot.frame) & g["table_x"].notna()]
        if doubles or not len(mine) or not len(lands):
            continue
        land = lands.iloc[0]
        if max(land.get("sigma_x", 0.0), land.get("sigma_y", 0.0)) > SPOT_KNOWN_CM:
            continue
        to_baseline = land.table_x if shot.player_side == "far" else COURT_W - land.table_x
        drift = (land.table_y - shot.table_y) / max(abs(land.table_x - shot.table_x), 100.0)
        if abs(land.table_y + drift * max(to_baseline, 0.0) - mine.iloc[-1].table_y) >= OUT_OF_REACH_CM:
            out[int(rid)] = "out_of_position"
    return out


def build_profiles(events_df, match_df=None, names=None, end_swaps=None, fps=None):
    """events_df: rally_events_resolved.csv (player_side near/far). Returns
    a JSON-ready dict: {"match": {...}, "coverage": {...}, "players": {...}}.
    fps: the video's frame rate; when given, every pattern lists "moments"
    (seconds into the video where each of its points starts)."""
    events = events_df.sort_values(["rally_id", "frame"]).reset_index(drop=True)
    seen = rally_outcomes.as_seen(events, fps or config.TRACKER_FRAME_RATE, end_swaps)
    seen["beaten_by"] = seen["rally_id"].map(_beaten_by(events, config.MATCH_TYPE == "doubles"))
    outcomes = score_reader.correct(seen) if "point" in seen else seen
    per_point, score = scoring.score_match_near_far(outcomes, end_swaps)
    side_maps = _player_maps(per_point)
    hits = events[events["event_type"] == "hit"]
    depths = _hitter_depths(events, match_df, side_maps)
    tracking = {}
    for p in PLAYERS:
        my_hits = [e.shot_type if isinstance(e.shot_type, str) else "unknown"
                   for e in hits.itertuples()
                   if side_maps.get(int(e.rally_id), {}).get(e.player_side) == p]
        d = np.asarray(depths[p])
        tracking[p] = {
            "shot_mix": pd.Series(my_hits).value_counts().to_dict() if my_hits else {},
            "position": {
                "hits_with_position": int(len(d)),
                "median_depth_behind_baseline_cm": None if not len(d) else int(np.median(d)),
                "net_share_pct": None if not len(d) else _pct(int((d < -(NET_X - SERVICE_LINE)).sum()), len(d)),
            },
        }
    result = _summarize(outcomes, per_point, score, tracking, names or {}, fps)
    if fps:
        # Store only the inputs needed to rescore: the calls as seen, before the score corrected any, and the original end
        # assignments. Changing a call must not swap the players on later clips.
        fields = ["rally_id", "server", "winner", "loser", "reason", "error_type",
                  "serve_fault", "start_frame", "end_frame", "n_hits"]
        fields += [c for c in ("point", "unsure", "deuce", "swapped", "rest", "doubt", "lined_up", "beaten_by") if c in seen]
        attempts = seen[fields].astype(object).where(seen[fields].notna(), None)
        result["_review_basis"] = {
            "fps": float(fps), "attempts": attempts.to_dict("records"),
            "near": {str(k): v["near"] for k, v in side_maps.items()},
        }
    return result


def _summarize(outcomes, per_point, score, tracking, names, fps):
    """One computation for original and reviewed reports. Tracking measurements stay fixed."""
    side_maps = _player_maps(per_point)
    by_rally = outcomes.set_index("rally_id")
    rally_start, rally_end = by_rally.start_frame, by_rally.end_frame

    # ---- one row per rally, in player terms --------------------------------
    rows = []
    scored = set(per_point.loc[per_point.scored, "rally_id"])
    after_match = {r.rally_id for r in per_point.itertuples() if "post_match_rally_ignored" in r.events}
    for o in outcomes.itertuples():
        rid = int(o.rally_id)
        m = side_maps.get(rid, {})
        server = m.get(o.server) if o.server in ("near", "far") else None
        rows.append({
            "rally_id": rid, "reason": o.reason, "error_type": o.error_type,
            "serve_fault": bool(o.serve_fault),
            "server": server,
            "receiver": next((p for p in PLAYERS if server and p != server), None),
            # A single resolved side cannot identify both players. The
            # scoreboard, clip labels and totals must agree on every call.
            "winner": m.get(o.winner) if rid in scored else None,
            "loser": m.get(o.loser) if rid in scored else None,
            "shots": int(o.n_hits),
            "beaten_by": getattr(o, "beaten_by", None),
            "manual": getattr(o, "manual", ""),
            "unsure": bool(getattr(o, "unsure", False)),
            "chance": getattr(o, "chance", None),
            "practice": bool(getattr(o, "practice", False)),
            "start_frame": int(rally_start.get(rid, 0)),
            "end_frame": int(rally_end.get(rid, 0)),
        })
    R = pd.DataFrame(rows)
    reviewed = R[R.manual != ""]
    if after_match:
        R = R[~R.rally_id.isin(after_match)]
        outcomes = outcomes[~outcomes.rally_id.isin(after_match)]
    points = R[R["winner"].isin(PLAYERS) & R["loser"].isin(PLAYERS)].copy()
    first_faults = R[R["reason"] == "first_serve_fault"]
    unconfirmed = R[R["reason"] == "serve_fault_unconfirmed"]
    # A point's last piece only shows its return if it also holds the serve (no rally piece came before it).
    resumed = set(outcomes.loc[outcomes.reason == "continued", "point"]) if "point" in outcomes else set()
    mid_point = set(outcomes.loc[outcomes.point.isin(resumed), "rally_id"]) if resumed else set()

    def bucket(n):
        return "short" if n <= SHORT_MAX else "long" if n >= LONG_MIN else "medium"
    points["unseen"] = points["reason"] == NOT_SEEN              # nobody knows how long these were, or how they ended
    points["bucket"] = points["shots"].map(bucket).where(~points["unseen"])
    # The same attempt order drives serve success and point results.
    SA = rally_outcomes.serve_attempts(outcomes, fps=fps or config.TRACKER_FRAME_RATE)
    points["double_fault"] = points["serve_fault"] & (points["loser"] == points["server"])
    points["second_serve"] = points.rally_id.isin(SA.loc[SA.attempt == 2, "rally_id"])
    points["ace"] = (points.manual == "ace") | (
        (points.manual == "") & (points["reason"] == "opponent_no_return") & (points["shots"] == 1)
        & (points["winner"] == points["server"]))
    points["missed_return"] = ((points["loser"] == points["receiver"]) & (points["shots"] <= RETURN_SHOTS)
                               & ~points.rally_id.isin(mid_point) & ~points["unseen"])

    # Every detected serve (not just decided points), in player terms.
    SA["player"] = [side_maps.get(int(r), {}).get(sv) for r, sv in zip(SA["rally_id"], SA["server"])]
    SA = SA[SA["player"].isin(PLAYERS) & (SA["result"] != "unknown")]

    players = {}
    for p in PLAYERS:
        opp = PLAYERS[1] if p == PLAYERS[0] else PLAYERS[0]
        won = points[points["winner"] == p]
        lost = points[points["loser"] == p]
        served = points[points["server"] == p]
        returned = points[points["receiver"] == p]
        first_serves = len(served)
        second_serve_pts = served[served["second_serve"]]

        missed_returns = lost[lost["missed_return"]]
        own_errors = lost[(lost["reason"] == "opponent_error") & ~lost["double_fault"] & ~lost["missed_return"]]
        err_by_type = own_errors["error_type"].fillna("unclassified").value_counts().to_dict()
        winners = won[(won["reason"] == "opponent_no_return") & ~won["ace"]]
        opp_errors = won[(won["reason"] == "opponent_error") & ~won["double_fault"]]
        beaten = lost[(lost["reason"] == "opponent_no_return") & ~lost["missed_return"]]

        beaten_by = {k: beaten[beaten["beaten_by"] == k] for k in ("opponent_at_net", "out_of_position")}

        mix = tracking[p]["shot_mix"]
        rally_shots = sum(v for k, v in mix.items() if k != "serve")

        my_sa = SA[SA["player"] == p]
        my_first = my_sa[my_sa["attempt"] == 1]
        stats = {
            "points_played": int(len(won) + len(lost)),
            "points_won": int(len(won)), "points_lost": int(len(lost)),
            "points_won_pct": _pct(len(won), len(won) + len(lost)),
            "won_by": {"winners": int(len(winners)), "aces": int(won["ace"].sum()),
                       "opponent_errors": int(len(opp_errors)),
                       "opponent_double_faults": int(won["double_fault"].sum()),
                       "unseen": int(won["unseen"].sum())},
            "lost_by": {"own_errors": {k: int(v) for k, v in err_by_type.items()},
                        "double_faults": int(lost["double_fault"].sum()),
                        "missed_returns": int(len(missed_returns)),
                        "unseen": int(lost["unseen"].sum()),
                        "opponent_winners": int(len(beaten)),       # all of them; beaten_by: the ones with a known cause
                        "beaten_by": {k: int(len(v)) for k, v in beaten_by.items()} if "beaten_by" in outcomes else None},
            "serve": {
                # counted over EVERY tracked serve (rally_outcomes.serve_attempts)
                "serves_tracked": int(len(my_sa)),
                "serves_in": int((my_sa["result"] == "in").sum()),
                "serves_in_pct": _pct((my_sa["result"] == "in").sum(), len(my_sa)),
                "first_serves": int(len(my_first)),
                "first_serve_faults": int((my_first["result"] == "fault").sum()),
                "first_serve_in_pct": _pct((my_first["result"] == "in").sum(), len(my_first)),
                "second_serves": int((my_sa["attempt"] == 2).sum()),
                "second_serves_in": int(((my_sa["attempt"] == 2) & (my_sa["result"] == "in")).sum()),
                "second_serve_in_pct": _pct(((my_sa["attempt"] == 2) & (my_sa["result"] == "in")).sum(),
                                            (my_sa["attempt"] == 2).sum()),
                "points_served": int(first_serves),
                # missed serves where it's unknown whether it was the first or second serve
                "unconfirmed_serve_faults": int((unconfirmed["server"] == p).sum()),
                "double_faults": int(lost["double_fault"].sum()),
                "aces": int(won["ace"].sum()),
                "service_points_won_pct": _pct((served["winner"] == p).sum(), len(served)),
                "first_serve_points": int(len(served) - len(second_serve_pts)),
                "first_serve_points_won_pct": _pct((served[~served["second_serve"]]["winner"] == p).sum(),
                                                   len(served) - len(second_serve_pts)),
                "second_serve_points": int(len(second_serve_pts)),
                "second_serve_points_won_pct": _pct((second_serve_pts["winner"] == p).sum(),
                                                    len(second_serve_pts)),
            },
            "return": {"return_points": int(len(returned)),
                       "return_points_won_pct": _pct((returned["winner"] == p).sum(), len(returned))},
            # shots per decided point (serve included); the same match for both players
            "avg_rally_shots": None if points["unseen"].all() else round(float(points["shots"][~points["unseen"]].mean()), 1),
            "short_point_max_shots": SHORT_MAX,
            "rally_length": {b: {"played": int((points["bucket"] == b).sum()),
                                 "won": int(((points["bucket"] == b) & (points["winner"] == p)).sum())}
                             for b in ("short", "medium", "long")},
            "shot_mix": {k: int(v) for k, v in mix.items()},
            # unreliable (see _playstyle) -- reported, never used for conclusions
            "volley_share_pct_unreliable": _pct(mix.get("volley", 0), rally_shots),
            "position": tracking[p]["position"],
        }
        players[p] = {
            "id": p,
            "name": names.get(p) or ("Player 1" if p == PLAYERS[0] else "Player 2"),
            "start_end": "near" if p == PLAYERS[0] else "far",
            "stats": stats,
        }
        weaknesses, strengths = _patterns(stats)
        if fps:
            # Which points each pattern counts, so the report can say where
            # to look in the video ("see the moments").
            bucket_lost = {b: lost[lost["bucket"] == b] for b in ("short", "long")}
            bucket_won = {b: won[won["bucket"] == b] for b in ("short", "long")}
            # first-serve faults from the same serve list the percentage uses
            fault_rallies = my_first.loc[my_first["result"] == "fault", "rally_id"]
            first_fault_rows = pd.DataFrame({"start_frame": [int(rally_start.get(int(r), 0)) for r in fault_rallies],
                                                                              "end_frame": [int(rally_end.get(int(r), 0)) for r in fault_rallies]})
            weak_rows = {
                **{f"errors_{k}": own_errors[own_errors["error_type"].fillna("unclassified") == k] for k in err_by_type},
                "double_faults": lost[lost["double_fault"]],
                "missed_returns": missed_returns,
                "opponent_winners": beaten[~beaten["beaten_by"].isin(beaten_by)], **beaten_by,
                "first_serve_pct": first_fault_rows,
                "serve_points": served[served["loser"] == p],
                "rally_short": bucket_lost["short"], "rally_long": bucket_lost["long"],
            }
            strong_rows = {
                "winners": winners, "aces": won[won["ace"]], "draws_errors": opp_errors,
                "serve_points": served[served["winner"] == p],
                "return_points": returned[returned["winner"] == p],
                "rally_short": bucket_won["short"], "rally_long": bucket_won["long"],
            }
            for pats, rows_by_id in ((weaknesses, weak_rows), (strengths, strong_rows)):
                for pat in pats:
                    if pat["id"] in rows_by_id:
                        pat["moments"] = _moments(rows_by_id[pat["id"]], fps)
                        pat["clips"] = _clips(rows_by_id[pat["id"]], fps)
        players[p]["weaknesses"] = weaknesses
        players[p]["strengths"] = strengths
        players[p]["playstyle"] = _playstyle(stats)

    decided = len(points)
    candidates = R[~R.reason.isin(["no_hit_detected", "between_points", "continued",
                                  "first_serve_fault", "serve_fault_unconfirmed"])]
    unresolved = candidates[~candidates.index.isin(points.index)]
    coverage = {
        "rallies_detected": int(len(rows)),
        "after_match": len(after_match),
        "possible_points": len(candidates),
        "points_decided": int(decided),
        "first_serve_faults": int(len(first_faults)),
        "unconfirmed_serve_faults": int(len(unconfirmed)),
        "rallies_undecided": len(unresolved),
        "notes": [
            f"Called a winner for {decided} of {len(candidates)} possible points. "
            "Points without a winner are excluded from win and loss totals.",
            *([f"{len(unconfirmed)} missed serve{'s' if len(unconfirmed) > 1 else ''} couldn't be told apart as first or second, "
               "so no double fault or lost point is counted for that."] if len(unconfirmed) else []),
            "In/out calls for balls landing on the far half of the court are less precise "
            "(positions there can be off by up to about a metre), so depth placement on that side is not shown.",
            "Where a player stands is only measured while they're at the end closest to the camera.",
        ],
    }
    practice = R[R.practice & (R.manual == "")]
    if len(practice) and fps:
        until = coverage["practice_s"] = int(practice.end_frame.max() / fps)
        coverage["notes"].append(f"The first {until // 60}:{until % 60:02d} look like practice and are not counted. "
                                 "If that is wrong, set the points under practice clips.")
    if after_match:
        coverage["notes"].append(f"Excluded {len(after_match)} sequences after the match ended.")
    match = {
        "score": {"sets_won": score.get("sets_won"), "completed_sets": score.get("completed_sets"),
                  "match_winner": score.get("match_winner")},
        "points_scored": int(score.get("rallies_scored", 0)),
    }
    out = {"fixes": FIXES, "match": match, "coverage": coverage, "players": players,
            "min_sample": {"occurrences": MIN_OCCURRENCES, "chances": MIN_SAMPLE}}
    if fps:
        out["points"] = _points_timeline(per_point, side_maps, rally_start, rally_end, fps)
        groups = {"uncalled": unresolved, "uncertain_serve": unconfirmed,
                  "unsure": points[points.unsure], "first_fault": first_faults, "called": points[~points.unsure],
                  "left_out": R[R.reason == "between_points"], "reviewed": reviewed}
        out["review"] = {}
        for group, rows in groups.items():
            if group != "reviewed":
                rows = rows[rows.manual == ""]
            # The shakiest call first; practice after the play that was left out during the match.
            rows = rows.sort_values("chance") if group == "unsure" else rows.sort_values(["practice", "start_frame"])
            clips = _review_clips(rows, fps)
            for clip, row in zip(clips, rows.itertuples()):
                clip.update(server=row.server if row.server in PLAYERS else None,
                            winner=row.winner if row.winner in PLAYERS else None,
                            ending=_ending(row))
                if row.rally_id in after_match:
                    clip["after_match"] = True
                if row.practice and not row.manual:
                    clip["practice"] = True
            out["review"][group] = clips
    return out


# A moment is when the point is decided: the ball into the net or out, the
# shot the opponent couldn't reach (the rally's last event). Clips start a
# little before it, so you see the shot happen, and stop just after
# (Rudra, Nov 1: "a couple seconds back, but not a long time").
CLIP_BEFORE_S = 3
CLIP_AFTER_S = 2


def _ending(row):
    if row.manual:
        return row.manual
    if row.reason == "first_serve_fault":
        return "first_fault"
    if row.reason == "between_points":
        return "no_point"
    if row.winner not in PLAYERS:
        return None
    if row.serve_fault:
        return "double_fault"
    if row.reason == NOT_SEEN:
        return NOT_SEEN
    if row.reason == "opponent_no_return":
        return "ace" if row.ace else "winner"
    return row.error_type if row.error_type in ("net", "long", "wide") else "out"


def _review_clips(rows, fps):
    """Keep each candidate separate. The last detected contact may precede the ending."""
    return [{"rally_id": int(r.rally_id),
             "moment": round(r.end_frame / fps, 1),
             "clip": [max(0, round(r.start_frame / fps - CLIP_BEFORE_S, 1)),
                      round(r.end_frame / fps + 4, 1)]}
            for r in rows.itertuples()]


def _moments(rows, fps):
    """Seconds into the video where these points are decided, in order."""
    return sorted({int(f / fps) for f in rows["end_frame"]})


def _clips(rows, fps):
    """[start, end] seconds around each moment, for the report's video player."""
    clips = {}
    for f in rows["end_frame"]:
        t = f / fps
        clips.setdefault(int(t), [round(max(0.0, t - CLIP_BEFORE_S), 1), round(t + CLIP_AFTER_S, 1)])
    return [clips[k] for k in sorted(clips)]


def _points_timeline(per_point, side_maps, rally_start, rally_end, fps):
    """Every point in order with the score BEFORE it, for the video's scoreboard."""
    out = []
    for r in per_point.sort_values("rally_id").itertuples():
        rid = int(r.rally_id)
        m = side_maps.get(rid, {})
        out.append({"s": round(rally_start.get(rid, 0) / fps, 1), "e": round(rally_end.get(rid, 0) / fps, 1),
                    "server": r.server if r.server in PLAYERS else None,
                    "winner": r.point_winner if r.point_winner in PLAYERS else None,
                    "near": m.get("near"), **r.before})
    return out


def out_of(pid, kind):
    """What a pattern's chances are, so "10 of 48" can say of what."""
    return OUT_OF.get(pid) or ("points lost" if kind == "weakness" else "points won")


def _pattern(pid, kind, tier, title, detail, points, occurrences, chances):
    confident = occurrences >= MIN_OCCURRENCES and chances >= MIN_SAMPLE
    return {"id": pid, "kind": kind, "tier": tier, "title": title, "detail": detail,
            "points": int(points), "occurrences": int(occurrences), "chances": int(chances),
            "out_of": out_of(pid, kind),
            "low_sample": not confident}


def _patterns(s):
    """Two tiers.
    headline: categories that PARTITION the player's lost points (own
      errors by type, double faults, missed returns, opponent winners) and won points
      (winners, aces, opponent errors). They never double-count, so the
      ranking honestly answers "what cost / won this player the most points"
      and the points add up to the total.
    context: rates that explain the headline (first-serve %, serve and return
      points won, rally length). They overlap with the headline points, so
      they're shown as supporting insights, never ranked against them."""
    W, S = [], []
    lost, won = s["points_lost"], s["points_won"]
    sv, rt, rl = s["serve"], s["return"], s["rally_length"]

    # ---- headline weaknesses (partition of points lost) -------------------
    for etype, n in s["lost_by"]["own_errors"].items():
        W.append(_pattern(f"errors_{etype}", "weakness", "headline", f"Errors {ERROR_WORDS.get(etype, etype)}",
                          f"{n} of {lost} points lost were their own shot going {ERROR_WORDS.get(etype, etype)}.",
                          n, n, lost))
    if sv["double_faults"]:
        fs = (f"; only {sv['first_serve_in_pct']}% of first serves went in"
              if sv["first_serve_in_pct"] is not None else "")
        W.append(_pattern("double_faults", "weakness", "headline", "Double faults",
                          f"{sv['double_faults']} double faults in {sv['points_served']} service points{fs}.",
                          sv["double_faults"], sv["double_faults"], sv["points_served"]))
    if s["lost_by"]["missed_returns"]:
        n, k = s["lost_by"]["missed_returns"], rt["return_points"]
        W.append(_pattern("missed_returns", "weakness", "headline", "Missed returns",
                          f"{n} of {k} points on return were over before the rally started: the serve didn't come back in.",
                          n, n, k))
    known = s["lost_by"]["beaten_by"] or {}              # None: a report from before this was worked out
    if known.get("opponent_at_net"):
        n = known["opponent_at_net"]
        W.append(_pattern("opponent_at_net", "weakness", "headline", "Opponent finishing at the net",
                          f"{n} of {lost} points lost were put away by the opponent from inside the service line.", n, n, lost))
    if known.get("out_of_position"):
        n = known["out_of_position"]
        W.append(_pattern("out_of_position", "weakness", "headline", "Caught too far from the ball",
                          f"{n} of {lost} points lost were shots that went {OUT_OF_REACH_CM / 100:.0f} m or more from where "
                          "they had just hit, and they didn't get there.", n, n, lost))
    if s["lost_by"]["opponent_winners"] > sum(known.values()):
        n = s["lost_by"]["opponent_winners"] - sum(known.values())
        W.append(_pattern("opponent_winners", "weakness", "headline", "Beaten by shots they couldn't return",
                          f"{n} of {lost} points lost were opponent shots in a rally that they didn't get back.", n, n, lost))

    # ---- headline strengths (partition of points won) ---------------------
    wb = s["won_by"]
    if wb["winners"]:
        S.append(_pattern("winners", "strength", "headline", "Hitting shots the opponent can't return",
                          f"{wb['winners']} of {won} points won were rally shots the opponent didn't get back.",
                          wb["winners"], wb["winners"], won))
    if wb["aces"]:
        S.append(_pattern("aces", "strength", "headline", "Unreturned serves",
                          f"{wb['aces']} of {won} points won were serves the opponent didn't return.",
                          wb["aces"], wb["aces"], won))
    if wb["opponent_errors"]:
        S.append(_pattern("draws_errors", "strength", "headline",
                          "Keeping the ball in play until the opponent misses",
                          f"{wb['opponent_errors']} of {won} points won came from opponent errors in a rally.",
                          wb["opponent_errors"], wb["opponent_errors"], won))

    # ---- context insights --------------------------------------------------
    if sv["first_serves"]:
        fs_in = sv["first_serve_in_pct"]
        if fs_in is not None and fs_in < 60:
            n2 = sv["second_serve_points"]
            l2 = n2 - round((sv["second_serve_points_won_pct"] or 0) * n2 / 100)
            W.append(_pattern("first_serve_pct", "weakness", "context", "Missing first serves",
                              f"Only {sv['first_serves'] - sv['first_serve_faults']} of {sv['first_serves']} first serves "
                              f"went in ({fs_in}%)" + (f"; lost {l2} of {n2} points played on a second serve." if n2 else "."),
                              max(l2, 0), sv["first_serve_faults"], sv["first_serves"]))
        elif fs_in is not None and fs_in >= 65:  # noqa
            S.append(_pattern("first_serve_pct", "strength", "context", "Reliable first serve",
                              f"{fs_in}% of first serves went in.", 0,
                              sv["first_serves"] - sv["first_serve_faults"], sv["first_serves"]))
        pw = sv["service_points_won_pct"]
        n = round((pw or 0) * sv["points_served"] / 100)
        if pw is not None and pw >= 55:
            S.append(_pattern("serve_points", "strength", "context", "Winning on serve",
                              f"Won {pw}% of service points ({n} of {sv['points_served']}).", n, n, sv["points_served"]))
        elif pw is not None and pw < 45:
            W.append(_pattern("serve_points", "weakness", "context", "Losing on serve",
                              f"Won only {pw}% of service points ({n} of {sv['points_served']}).",
                              sv["points_served"] - n, sv["points_served"] - n, sv["points_served"]))
    if rt["return_points"]:
        pw = rt["return_points_won_pct"]
        n = round((pw or 0) * rt["return_points"] / 100)
        if pw is not None and pw >= 50:
            S.append(_pattern("return_points", "strength", "context", "Winning on return",
                              f"Won {pw}% of return points ({n} of {rt['return_points']}).", n, n, rt["return_points"]))
    for b, label in (("short", f"short points ({SHORT_MAX} shots or fewer)"), ("long", f"long rallies ({LONG_MIN}+ shots)")):
        played, w = rl[b]["played"], rl[b]["won"]
        if played and (played - w) / played >= 0.6:
            W.append(_pattern(f"rally_{b}", "weakness", "context", f"Losing {label}",
                              f"Lost {played - w} of {played} {label}.", played - w, played - w, played))
        elif played and w / played >= 0.6:
            S.append(_pattern(f"rally_{b}", "strength", "context", f"Winning {label}",
                              f"Won {w} of {played} {label}.", w, w, played))

    def rank(lst):
        out = []
        for tier in ("headline", "context"):
            t = [p for p in lst if p["tier"] == tier]
            # A miss whose direction was never seen can't be practised: it ranks behind everything that can.
            ranked = sorted([p for p in t if not p["low_sample"]],
                            key=lambda p: (p["id"] == "errors_unclassified", -p["points"], -p["occurrences"]))
            for i, p in enumerate(ranked):
                p["rank"] = i + 1
                p["top"] = tier == "headline" and i < TOP_N
            out += ranked + [p for p in t if p["low_sample"]]
        return out
    return rank(W), rank(S)


def _playstyle(s):
    # Position comes from the player's tracked feet. The shot-type "volley"
    # label is NOT used: it means "no bounce detected before the hit", so
    # every missed bounce makes a false volley (job clip: 26% "volleys",
    # 0% of shots from inside the service line).
    tags, bits = [], []
    pos = s["position"]
    if pos["median_depth_behind_baseline_cm"] is not None and pos["hits_with_position"] >= 5:
        depth = pos["median_depth_behind_baseline_cm"]
        net = pos["net_share_pct"] or 0
        if net >= 35:
            tags.append("Net player")
            bits.append(f"comes forward a lot ({net}% of shots from inside the service line)")
        elif net >= 15:
            tags.append("All-court player")
            bits.append(f"mixes baseline play with trips forward ({net}% of shots from inside the service line)")
        else:
            tags.append("Baseline player")
            where = ("right around the baseline" if abs(depth) < 75 else
                     f"about {round(abs(depth) / 100)} big steps {'behind' if depth >= 0 else 'inside'} the baseline")
            bits.append(f"stays back, typically hitting from {where}")
    rl = s["rally_length"]
    played = sum(v["played"] for v in rl.values())
    if played >= MIN_SAMPLE:
        short_share = rl["short"]["played"] / played
        if short_share >= 0.7:
            tags.append("Short points")
            bits.append(f"most points ({round(100 * short_share)}%) are over within {SHORT_MAX} shots")
        elif rl["long"]["played"] / played >= 0.3:
            tags.append("Grinder")
            bits.append("plays plenty of long rallies")
    errs = s["lost_by"]["own_errors"]
    if sum(errs.values()) >= MIN_OCCURRENCES:
        top = max(errs, key=errs.get)
        bits.append(f"misses most often {ERROR_WORDS.get(top, top)}")
    sv = s["serve"]
    if sv["first_serves"] >= MIN_SAMPLE and sv["first_serve_in_pct"] is not None:
        bits.append(f"lands {sv['first_serve_in_pct']}% of first serves")
    summary = (tags[0] + ": " if tags else "") + "; ".join(bits)
    return {"tags": tags, "summary": (summary[0].upper() + summary[1:] + ".") if summary else
            "Not enough tracked points to describe a playstyle yet."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events")
    ap.add_argument("--match", help="match_data.csv (player positions)")
    ap.add_argument("--names", help="comma-separated: player at the near end at the start, then far")
    ap.add_argument("--out")
    ap.add_argument("--fps", type=float, help="video frame rate: adds video times for each pattern")
    a = ap.parse_args()
    names = {}
    if a.names:
        n = [x.strip() for x in a.names.split(",")]
        names = {PLAYERS[i]: n[i] for i in range(min(2, len(n))) if n[i]}
    match_df = pd.read_csv(a.match) if a.match else None
    prof = build_profiles(pd.read_csv(a.events), match_df, names, fps=a.fps)
    text = json.dumps(prof, indent=2, default=str)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
