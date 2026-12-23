"""Who serves and when, from player positions alone (no ball).

A serve formation: both players near their baselines on opposite sides of the centre mark, the near player still.
The server is the one standing closer to the centre mark. The side the near player stands on says deuce or ad.
"""
import cv2
import numpy as np
import pandas as pd

import config

NET, LEN, WID = float(config.NET_POSITION_OFFSET), float(config.TABLE_W), float(config.TABLE_H)
MID = WID / 2
STILL_FRAMES, STILL_CM = 30, 40        # the near player moves less than this over about a second
MIN_FRAMES = 24
NEAR_X, FAR_X, LATERAL = 180, 1100, 200     # cm: near player this close to the baseline, far player this deep, this far apart
SAME_POINT_S = 20.0                    # first and second serve come this close together
PARTNER_MID, PARTNER_CM = 500.0, 150.0  # doubles: the server's partner stands closer to the net than this, the returner's further
CHANGE_COST = 3.0                      # doubles: evidence needed to say the other end serves now
FAR_JUMP, NEAR_JUMP = 170, 110         # cm between two frames: the video was cut there


def court_positions(players, image_to_court):
    """raw player boxes + cx (along the court), cy (across), in cm."""
    d = players.dropna(subset=["x1"]).copy()
    H = np.asarray(image_to_court, float)
    mx = ((d.x1 + d.x2) / 2).to_numpy(float)
    p = cv2.perspectiveTransform(np.c_[mx, d.y2].reshape(-1, 1, 2).astype(float), H)[:, 0]
    d["cx"], d["cy"] = p[:, 0], p[:, 1]
    # The net often hides the far player's feet, so their depth is unreliable: read the sideways position at the far baseline.
    a, b = cv2.perspectiveTransform(np.array([[[LEN, 0]], [[LEN, WID]]], float), np.linalg.inv(H))[:, 0]
    my = a[1] + (mx - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
    lateral = cv2.perspectiveTransform(np.c_[mx, my].reshape(-1, 1, 2), H)[:, 0, 1]
    far = d.cx.to_numpy() >= NET
    d.loc[far, "cy"] = lateral[far]
    return d


def _follow(part, n, along):
    """One player's (x, y) per frame: the surest box inside the court's width, close to where they were."""
    out, last, last_f = np.full((n, 2), np.nan), None, -999
    for f, g in part.groupby("frame", sort=True):
        a = g[["cx", "cy", "confidence"]].to_numpy(float)
        score = 2.0 * a[:, 2] - np.abs(a[:, 1] - np.clip(a[:, 1], 0, WID)) / 250.0
        if last is not None and f - last_f < 45:
            score -= np.minimum(np.hypot((a[:, 0] - last[0]) / along, a[:, 1] - last[1]) / 200.0, 3.0)
        last, last_f = a[int(np.argmax(score)), :2], f
        out[int(f)] = last
    return out


def _steady(a, gap=30):
    """Fill short gaps, then a running median."""
    s = pd.Series(a)
    missing = s.isna()
    run = missing.groupby((~missing).cumsum()).transform("sum")
    f = s.interpolate(limit_area="inside")
    f[missing & (run > gap)] = np.nan
    return f.rolling(9, center=True, min_periods=1).median().to_numpy()


def tracks(players, image_to_court):
    """{'near'|'far': (frames, 2) positions in cm} for the two players on this court."""
    d = court_positions(players, image_to_court)
    n = int(d.frame.max()) + 1 if len(d) else 0
    d = d[(d.cy > -380) & (d.cy < 1220) & (d.cx > -900) & (d.cx < 3400)]
    return {"near": _follow(d[d.cx < NET], n, 1), "far": _follow(d[d.cx >= NET], n, 3)}


def cuts(tr):
    """Frames where the video was cut: a player jumps between two neighbouring frames."""
    hit = np.zeros(len(tr["near"]), bool)
    for side, limit in (("near", NEAR_JUMP), ("far", FAR_JUMP)):
        x, y = tr[side].T
        i = np.where(~np.isnan(y))[0]
        d = np.abs(np.diff(y[i])) + (np.abs(np.diff(x[i])) if side == "near" else 0)
        hit[i[1:][(d > limit) & (np.diff(i) <= 3)]] = True
    out, last = [], -999
    for f in np.where(hit)[0]:
        if f - last > 45:
            out.append(int(f))
        last = f
    return out


def _server_score(near_x, near_off, far_off, far_seen):
    """> 0: the near player serves."""
    v = (abs(far_off) if far_seen > 0.5 and not np.isnan(far_off) else 220) - abs(near_off)
    return v / 100.0 + float(np.clip((near_x + 150) / 120.0, -1.0, 1.0))


def _team_score(near_gap, far_gap):
    """Doubles, > 0: the near team serves. The server's partner stands close to the net, the returner's partner further back."""
    near, far = (0.0 if np.isnan(g) else (PARTNER_MID - g) / PARTNER_CM for g in (near_gap, far_gap))
    return float(np.clip(near - far, -2.0, 2.0))


def _whole_games(scores):
    """One end serves for a whole game: the most likely run of ends (+1 near, -1 far), given the score of each line-up."""
    if not scores:
        return []
    best, back = np.array([scores[0], -scores[0]]), []
    for v in scores[1:]:
        stay, change = best, best[::-1] - CHANGE_COST
        back.append(change > stay)
        best = np.maximum(stay, change) + (v, -v)
    k = int(best.argmax())
    out = [k]
    for b in back[::-1]:
        k = 1 - k if b[k] else k
        out.append(k)
    return [1 - 2 * k for k in out[::-1]]


def formations(tr, fps=30.0):
    """[{start, end, side, deuce, point}]: each time the players line up for a serve. Line-ups of one point share `point`.
    Doubles: tr holds the players furthest back, and "partner" (frames, 2, 2), for the near and the far team how far the
    partner stands from the net and where across the court."""
    doubles = "partner" in tr
    n = len(tr["near"])
    if not n:
        return []
    (nx, ny), (fx, fy) = ((_steady(tr[s][:, 0]), _steady(tr[s][:, 1])) for s in ("near", "far"))

    def moved(a):
        r = pd.Series(a).rolling(STILL_FRAMES, center=True, min_periods=STILL_FRAMES * 2 // 3)
        return (r.max() - r.min()).to_numpy()

    with np.errstate(invalid="ignore"):
        ok = ((moved(nx) < STILL_CM) & (moved(ny) < STILL_CM) & (nx < NEAR_X) & (nx > -700) & (np.abs(ny - MID) > 40))
        opposite = ((ny - MID) * (fy - MID) < 0) & (np.abs(ny - fy) > LATERAL) & (fx > FAR_X)
        if doubles:                  # partners cover one half each; the two players at the back can be on the same side
            opposite = np.ones(n, bool)
            for y, partner in ((ny, tr["partner"][:, 0, 1]), (fy, tr["partner"][:, 1, 1])):
                opposite &= ~((_steady(partner) - MID) * (y - MID) > 0)
            ok &= opposite
        else:
            ok &= np.where(np.isnan(fy), True, opposite)
    found, f = [], 0
    while f < n:
        if not ok[f]:
            f += 1
            continue
        g = f
        while g + 1 < n and ok[g + 1:g + 6].any() and abs(ny[g + 1] - ny[g]) < 100:
            g += 1
        if g - f + 1 >= MIN_FRAMES:
            s = slice(f, g + 1)
            med = [float(np.nanmedian(a[s])) if (~np.isnan(a[s])).any() else np.nan for a in (nx, ny, fy)]
            if doubles:
                score = _team_score(*(float(np.nanmedian(a)) if (~np.isnan(a)).any() else np.nan
                                      for a in tr["partner"][s, :, 0].T))
            else:
                score = _server_score(med[0], med[1] - MID, med[2] - MID, float((~np.isnan(fy[s])).mean()))
            found.append(dict(start=f, end=g, deuce=med[1] > MID, far_y=med[2], score=score))
        f = g + 1
    if doubles:
        if not any(s["score"] for s in found):           # no partner in sight all match: nothing says who serves
            return []
        for s, v in zip(found, _whole_games([s["score"] for s in found])):
            s["score"] = v
            if v < 0 and not np.isnan(s["far_y"]):       # the server says deuce or ad: both returners may stand back
                s["deuce"] = s["far_y"] < MID
    points = []
    for s in found:
        s["side"] = "near" if s["score"] > 0 else "far"
        last = points[-1][-1] if points else None
        if last and last["deuce"] == s["deuce"] and last["side"] == s["side"] and (s["start"] - last["end"]) / fps < SAME_POINT_S:
            points[-1].append(s)
        else:
            points.append([s])
    return [dict(start=s["start"], end=s["end"], side=s["side"], deuce=bool(s["deuce"]), point=k)
            for k, g in enumerate(points) for s in g]
