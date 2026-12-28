"""One winner per point.

A point can be tracked as several pieces of play: a first-serve fault, the second serve, a rally the ball tracker
lost for a moment. Serve formations and tennis rules put the pieces together, and the last piece decides the point.
point_finder adds the columns used here to the events: formation (id, -1 = none seen), formation_side,
formation_deuce and cut_before (the video was cut between this piece and the previous one).
"""
import pandas as pd

import config

OTHER = {"near": "far", "far": "near"}
CHAIN_S = 10.0              # play that starts again this soon after a lone serve, with no new line-up, still belongs to that
                            # point, nearly always; a ball or two hit this soon after a point is just knocked back
REST_S = 4.5                # the next point starts no sooner than this: until then it is still the same rally
SECOND_SERVE_S = 26.0       # a second serve comes this soon after a fault that was seen: mostly 5-12 s, up to 29 s when the ball
                            # has to be fetched. The next point is served from the other side
PERHAPS_FAULT_S = 14.0      # ... and this soon after a serve that only may have been one: all 88 seen second serves did, while
                            # the next point nearly always starts later
SHORT_S = 2.5               # a piece this short can be a missed serve
FAULT_S = 3.0               # the same across a cut in the video: the returner often still hits the missed serve back
DEAD_S = 1.0                # a ball hit this long after one that landed out is just knocked back
KNOCKED_BACK = 2            # ... with no more hits than this
RALLY_S = 4.0               # a piece longer than this was a real rally, not a fault
SAME_SPOT_CM = 75.0         # after a point the server changes sides, so the same spot means a second serve
SEEN_LITTLE = 0.4           # the ball is in fewer of the frames after the last hit than this: the ending is a guess
SPOT_KNOWN_CM = 400.0       # a landing spot this uncertain (one sigma) cannot say in or out
SERVE_DEPTH_CM = 150.0      # a serve is hit no further than this inside the baseline
VOLLEY_CM = 640.0           # nobody plays a volley further from the net than this: a ball stopped or tapped there is dead
FAULT_SEEN = ("first_serve_fault", "serve_fault_unconfirmed")      # reasons
NOT_SEEN = "not_seen"       # reason: a point was played, but only its serve was seen


def _behind_baseline(hit):
    x = hit["table_x"]
    return x < SERVE_DEPTH_CM if hit["player_side"] == "near" else x > config.TABLE_W - SERVE_DEPTH_CM


def without_dead_touches(events, doubles=False):
    """Players tap the ball back, stop it or knock it away once the point is over. Such a touch at the end of a rally is not
    its last shot: the rally ended with the ball before it."""
    dead = []
    for _, g in events.sort_values("frame", kind="stable").groupby("rally_id"):
        while _dead_touch(g, doubles):
            last = max(i for i, k in enumerate(g.event_type) if k == "hit")
            dead += g.index[last:].tolist()
            g = g.iloc[:last]
    return events.drop(index=dead).reset_index(drop=True)


def _dead_touch(g, doubles):
    """Was the ball already dead at the last hit of this rally (g: its events in order)?"""
    hits = [i for i, k in enumerate(g.event_type) if k == "hit"]
    if len(hits) < 2:
        return False
    before, hit = g.iloc[hits[-2]], g.iloc[hits[-1]]
    if doubles and before.player_side == hit.player_side:       # a side hits once: the second touch only stops the ball.
        return True                                             # In singles it is as often the other player's shot, misread
    if hits[-1] < len(g) - 1:                                   # it landed somewhere, so it was a real shot
        return False
    landed = g.iloc[hits[-2] + 1:hits[-1]]
    landed = landed[landed.event_type == "bounce"]
    if len(landed):
        return pd.notna(landed.in_bounds.iloc[0]) and not landed.in_bounds.iloc[0]
    return pd.notna(hit.table_x) and abs(hit.table_x - config.TABLE_W / 2) > VOLLEY_CM


def group_pieces(events, out, fps):
    """Rows of `out` (sorted by start) -> list of points: rows, the row with the deciding serve, its formation. Play that
    belongs to no point, a ball knocked back after one, is in none of them."""
    hits = events[events.event_type == "hit"].sort_values("frame").groupby("rally_id").first()
    info = events.groupby("rally_id").first()
    points, dead = [], None            # dead: when the ball was last hit after the point was over
    for i, r in out.iterrows():
        e = info.loc[r.rally_id]
        fo = None if e.formation < 0 else (int(e.formation), e.formation_side, bool(e.formation_deuce))
        cur = points[-1] if points else None
        if cur is None:
            points.append(dict(rows=[i], fo=fo, serve=i if fo else None))
            continue
        prev = out.loc[cur["rows"][-1]]
        gap = float("inf") if e.cut_before else (r.start_frame - (dead or prev.end_frame)) / fps
        if fo is None and r.n_hits <= KNOCKED_BACK and gap <= CHAIN_S and (dead or DEAD_S <= gap and _over(events, prev)):
            dead = r.end_frame
            continue
        dead = None
        if _second_serve(prev, r, hits, cur["fo"], fo, fps):
            cur["rows"].append(i)
            cur["serve"], cur["fo"] = i, fo or cur["fo"]
            continue
        if fo is None:
            if gap < REST_S or gap <= CHAIN_S and _only_a_serve(prev):
                cur["rows"].append(i)
            else:
                points.append(dict(rows=[i], fo=None, serve=None))
            continue
        again = cur["fo"] and fo[1:] == cur["fo"][1:]
        if again and fo[0] == cur["fo"][0] and gap <= CHAIN_S:
            cur["rows"].append(i)
            continue
        played = (prev.end_frame - out.start_frame[cur["serve"] if cur["serve"] is not None else cur["rows"][0]]) / fps
        if e.cut_before:
            ace = prev.n_hits == 1 and prev.winner == cur["fo"][1] if cur["fo"] else False
            missed = again and fo[0] != cur["fo"][0] and played <= FAULT_S and not ace
        else:
            missed = again and played <= RALLY_S
        if missed and (r.start_frame - prev.end_frame) / fps <= _second_serve_wait(prev):
            cur["rows"].append(i)
            cur["serve"], cur["fo"] = i, fo
        elif gap < REST_S:
            cur["rows"].append(i)
        else:
            points.append(dict(rows=[i], fo=fo, serve=i))
    return points


def _over(events, r):
    """Did this rally end with a ball seen landing out? Then nothing that follows belongs to the point."""
    last = events[events.rally_id == r.rally_id].sort_values("frame").iloc[-1]
    return r.n_hits > 1 and last.event_type == "bounce" and last.pos_source == "measured" and \
        pd.notna(last.in_bounds) and not last.in_bounds


def _only_a_serve(r):
    return r.n_hits == 1 or r.reason in FAULT_SEEN


def _second_serve_wait(r):
    return SECOND_SERVE_S if r.reason in FAULT_SEEN else PERHAPS_FAULT_S


def _second_serve(a, b, hits, fo_a, fo_b, fps):
    """Did b start with the same server serving again from the same spot, right after a short piece a?"""
    if a.rally_id not in hits.index or b.rally_id not in hits.index:
        return False
    ha, hb = hits.loc[a.rally_id], hits.loc[b.rally_id]
    if ha.player_side != hb.player_side or not (_behind_baseline(ha) and _behind_baseline(hb)):
        return False
    if a.end_frame - a.start_frame > SHORT_S * fps or b.start_frame - a.end_frame > _second_serve_wait(a) * fps:
        return False
    if fo_a and fo_b and fo_a[0] != fo_b[0]:
        return fo_a[1:] == fo_b[1:]
    return abs(ha.table_y - hb.table_y) < SAME_SPOT_CM


def _ending_not_seen(events, rally_id):
    """The ball was hardly seen after the rally's last hit, or never seen coming down, or nobody can say where, so the
    winner is a guess."""
    last = events[events.rally_id == rally_id].sort_values("frame").iloc[-1]
    if last.event_type == "hit" or last.get("ball_seen", 1.0) < SEEN_LITTLE:
        return True
    if last.event_type == "bounce" and max(last.get("sigma_x", 0.0), last.get("sigma_y", 0.0)) > SPOT_KNOWN_CM:
        return True
    return last.event_type == "bounce" and last.pos_source != "measured" and not (
        pd.notna(last.in_bounds) and not last.in_bounds)


def _two_faults(events, out, rows):
    """Is a missed serve at the end of a point a double fault? Only if the first fault was seen too, or if it went into the
    net. Without either, the server won half of these points: the rest of the rally was not seen."""
    return (out.reason[rows[:-1]] == "first_serve_fault").any() or \
        (events[events.rally_id == out.rally_id[rows[-1]]].sort_values("frame").event_type.iloc[-1] == "net")


def decide(events, out, fps=config.TRACKER_FRAME_RATE):
    """Outcome rows with one award per point. Earlier pieces lose their winner: 'first_serve_fault' or 'continued'.
    unsure: calls worth a look by the players."""
    out = out.sort_values("start_frame").reset_index(drop=True).copy()
    out["point"] = -1
    out["unsure"] = False
    points = group_pieces(events, out, fps)
    knocked_back = ~out.index.isin([i for p in points for i in p["rows"]])
    out.loc[knocked_back, ["winner", "loser", "reason", "serve_fault"]] = [None, None, "between_points", False]
    for k, p in enumerate(points):
        rows, last = p["rows"], p["rows"][-1]
        out.loc[rows, "point"] = k
        for i in rows[:-1]:
            out.loc[i, ["winner", "loser"]] = None
            out.loc[i, "reason"] = "first_serve_fault" if p["serve"] is not None and i < p["serve"] else "continued"
        r = out.loc[last]
        server = p["fo"][1] if p["fo"] else r.server
        if r.reason in FAULT_SEEN:       # a lone miss and nothing followed
            out.loc[last, ["winner", "loser", "reason"]] = [OTHER[r.server], r.server, "opponent_error"]
            out.loc[last, "serve_fault"] = r.server == server      # a double fault, unless the other player hit it
        elif r.reason in ("ambiguous", "between_points"):
            h = events[(events.rally_id == r.rally_id) & (events.event_type == "hit")].sort_values("frame")
            hitter = h.player_side.iloc[-1] if len(h) else None
            stray = len(h) == 1 and p["fo"] is None       # one hit and nobody lined up to serve: a ball knocked back
            if hitter in OTHER and not stray:             # the last shot was never seen landing or coming back: most of those were misses
                out.loc[last, ["winner", "loser", "reason"]] = [OTHER[hitter], hitter, "opponent_error"]
                out.loc[last, "serve_fault"] = len(h) == 1 and hitter == server       # nothing but a missed serve
        if p["fo"]:
            out.loc[last, "server"] = server
        out.loc[last, "unsure"] = out.winner[last] in OTHER and _ending_not_seen(events, r.rally_id)
        if out.serve_fault[last] and not _two_faults(events, out, rows):
            out.loc[last, ["reason", "error_type", "serve_fault", "unsure"]] = [NOT_SEEN, None, False, True]
    return out
