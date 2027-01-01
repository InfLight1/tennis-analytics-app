"""Hits, bounces and landing spots by fitting 3D ball flight seen from one fixed camera.

find_events(ball, players, cam, fps, candidates, setups) -> DataFrame in the rally_events_resolved.csv format.

1. cam: the camera in 3D, from court_camera.calibrate.
2. candidate event times: kinks in the image path, gap edges, lowest points.
3. every pair of candidates within 2.6 s is fitted as one flight (linear least squares, gravity + drag),
   once for each pair of event labels, all pairs solved together.
4. dynamic programming over the flights picks serves, hits, bounces, net and ends.
5. the hits and bounces found so teach hit_sounds what they sound like in this video; step 4 again with the sound.
"""
from concurrent.futures import ProcessPoolExecutor
import contextlib

import numpy as np
import pandas as pd

import config
import court_camera
import frame_timing

G = 981.0
K_DRAG = 1.9e-4          # 1/cm, tennis ball
R_BALL = 3.3
NET_X = 1188.5
COURT_L, COURT_W = 2377.0, 823.0
WID, ALLEY = float(config.TABLE_H), float(config.DOUBLES_ALLEY)

P = dict(                # every tunable number
    sig_px=7.0,          # pixel noise of a box centre (4K)
    tau=12.0,            # inlier scale for scoring
    miss=0.06,           # cost per frame without a ball inside a flight
    max_span=2.6,        # s
    c_event=4.5,         # what one more hit or bounce must be worth, in well-explained frames
    c_rally=14.0,
    rest_s=2.0,          # nobody serves again sooner than this after a rally
    land_s=2.6,          # a shot lands within this
    turn_from=0.25,      # a seen landing (turning_points, 4K px): not sooner than this after the hit (s)
    turn_frames=5, turn_side=3, turn_gap=5,        # frames looked at on each side, needed there, and missing between them
    turn_px=6.0, turn_rise=10.0,                   # how far off a smooth path, and how far down and up
    turn_seen=0.5, turn_min=5, turn_off=40.0,      # share and number of the balls that lie on the shot's flight to it, how closely
    turn_start=0.4,      # s: half of those this soon after the hit as well
    land_net=50.0,       # cm from the net: a ball that comes down here was stopped by it
    land_late=0.5,       # s after the expected landing: later is the second bounce
    seen_to_ground=0.1,  # s of unseen flight allowed before an extrapolated landing may be called in
    hidden_s=1.2,        # the ball may be hidden this long between a bounce and the hit after it (behind a player)
    c_hidden=2.0,
    hidden_speed=2500.0, # cm/s: how far it can have gone meanwhile
    c_net=5.0,
    at_tape=100.0, c_at_tape=8.0,        # cm: a volley this close to the net that ends in the net is the shot before it
    lost_s=2.0, c_lost=10.0,             # a rally may go on this soon after a shot nobody could follow
    c_over_tape=12.0,    # a net call although the ball is seen above the tape right afterwards
    at_net=4,            # frames: an unseen flight ends in the net only if a ball is then seen there this long
    own_side=0.4, own_boxes=10, own_speed=150.0, own_past=450.0, own_still=10.0,     # a ball that dribbles down the net
    # (stayed_on_own_side): share and number of the balls seen on the hitter's side of it, how far it gets (4K px per s), how far
    # past the net it "landed" (cm), and how close to a box from before the shot is that same ball (4K px)
    c_hit_end=5.0,       # rally ending on a hit
    prior_w=0.5,
    border_px=3.1,                       # what a box adds to the ball at least: for the loose first sort only (over_our_court)
    size_a=1.0, size_b=0.0,              # how big the ball looks: a times its true size + b (4K px); measured per video
    size_sig=4.0, size_w=0.7, size_tol=2.5,        # px: how far one box, and a whole flight, may be off that
    person_cm=172.0, feet_px=8.0,        # doubles: how tall a player is, and how far off the feet of a box can be
    room_behind=300.0, room_beside=150.0,      # cm: how far behind the baseline and beside the court a player is at home
    beside_net=80.0,     # doubles: someone further outside the sidelines than this (cm) at the net is on a bench or a chair
    far_min_x=2250.0, far_serve_x=2400.0, early=14,
    setup=20.0, no_setup=6.0, setup_after=60, toss_w=0.5,
    slow_serve=1700.0, c_slow_serve=40.0,      # cm/s: a ball that leaves slower than this is the toss, not the serve
    short_serve=250.0,   # cm: a ball that comes down this far before the net, on the server's side, was bounced before the serve
    clearly_out=60.0,    # cm outside the court: no player goes on after a ball that lands there
    c_backward=20.0,     # nobody hits the ball fast toward the fence behind them: it was the other side
    reach=0.8, no_reach=1.5, c_reach=12.0,     # how far from a player's box in the picture (in body heights) the ball can be hit
    play_s=5.0, play_event=1.0, play_max=3.0,            # what the look of the players (play_judge) adds, per unit of log odds, up to this
                         # many: to a second of a rally, and to a hit (both that a point is on and that somebody there swings)
    sound_w=2.0, sound_max=5.0,          # what the sound (hit_sounds) adds to a hit or bounce, per unit of log odds, up to this many
)
DOUBLES = dict(          # four players hide the ball more often: a point needs less proof, but more room to the next one
    c_rally=10.0, rest_s=3.0, slow_serve=1300.0,
)

# node types
SN, SF, HN, HF, BN, BF, NT, EN, DN, DF = range(10)
NAMES = ["serve_near", "serve_far", "hit_near", "hit_far", "bounce_near", "bounce_far", "net", "end", "dead_near", "dead_far"]
NEXT = {SN: (BF, BN, NT, EN), SF: (BN, BF, NT, EN),
        HN: (BF, HF, NT, EN, BN), HF: (BN, HN, NT, EN, BF),
        BN: (HN, EN, DN), BF: (HF, EN, DF), NT: (EN, DN, DF),
        DN: (DN,), DF: (DF,)}
# "dead": the ball comes down again once the point is over. No part of the rally, but it tells how the last shot went:
# a ball that bounces on toward the fence was a landing, not the opponent's next shot.
NEAR_GROUND, FAR_GROUND, DEAD = (BN, DN), (BF, DF), (DN, DF)
PAIRS = [(a, b) for a in NEXT for b in NEXT[a]]


# ------------------------------------------------------------------ input preparation
def players_by_side(players, cam, nframes):
    """(nframes, 2, 2): ground position of the near and far player, smoothed; nan where unseen."""
    out = np.full((nframes, 2, 2), np.nan)
    d = players.dropna(subset=["x1"])
    d = d[(d.frame >= 0) & (d.frame < nframes)]
    if not len(d):
        return out
    g = cam.ground(np.c_[(d.x1 + d.x2) / 2, d.y2])
    X, Y = g[:, 0].copy(), g[:, 1].copy()
    base = cam.project([[COURT_L, 0, 0], [COURT_L, COURT_W, 0]])[0]
    mx = ((d.x1 + d.x2) / 2).to_numpy(float)
    my = base[0, 1] + (mx - base[0, 0]) * (base[1, 1] - base[0, 1]) / (base[1, 0] - base[0, 0])
    lateral = cam.ground(np.c_[mx, my])[:, 1]
    far = X > NET_X
    Y[far] = lateral[far]
    ok = np.isfinite(X) & (Y > -350) & (Y < 1170)
    area = ((d.x2 - d.x1) * (d.y2 - d.y1)).to_numpy()
    fr = d.frame.to_numpy().astype(int)
    for s, sel in enumerate(((X > -900) & (X < 900), (X > 1500) & (X < 3300))):
        m = ok & sel
        t = pd.DataFrame(dict(f=fr[m], x=X[m], y=Y[m], a=area[m]))
        # the far player is the one nearest the court, the near player the biggest box
        t["score"] = t.a if s == 0 else -(np.abs(t.y - 411) + 0.5 * np.abs(t.x - 2450))
        t = t.sort_values("score").groupby("f")[["x", "y"]].last()
        full = t.reindex(range(nframes)).rolling(31, center=True, min_periods=1).median()
        if s == 1:
            full["x"] = full.x.clip(lower=P["far_min_x"])
        out[:, s] = full.interpolate(limit=45, limit_direction="both").to_numpy()
    return out


def team_positions(players, cam):
    """Doubles: every player box over our court with its ground position (x, y) in cm.
    Depth comes from the feet and from how tall the box is: the net hides the feet of the far players."""
    d = players.dropna(subset=["x1"]).reset_index(drop=True)
    mx, tall = ((d.x1 + d.x2) / 2).to_numpy(float), np.maximum((d.y2 - d.y1).to_numpy(float), 1.0)
    feet = cam.ground(np.c_[mx, d.y2])
    reach = np.hypot(feet[:, 0] - cam.pos[0], feet[:, 1] - cam.pos[1])
    by_size = cam.f * P["person_cm"] / tall
    s_feet, s_size = reach ** 2 / (cam.f * cam.pos[2]) * P["feet_px"] + 10, 0.1 * by_size
    w = np.where(np.isfinite(reach), s_size ** 2 / (s_size ** 2 + s_feet ** 2), 0.0)
    depth = np.where(w > 0, np.nan_to_num(reach) * w + by_size * (1 - w), by_size)
    ray = cam.rays(np.c_[mx, d.y2])[:, :2]
    pos = cam.pos[:2] + ray / np.linalg.norm(ray, axis=1, keepdims=True) * depth[:, None]
    d = d.assign(x=pos[:, 0], y=pos[:, 1])
    room = np.minimum(P["beside_net"] + 0.45 * np.maximum((d.x - NET_X).abs() - 500, 0), 350)
    d = d[(d.y > -ALLEY - room) & (d.y < WID + ALLEY + room) & (d.x > -900) & (d.x < 3300)]
    d = d.sort_values(["track_id", "frame"])
    d[["x", "y"]] = d.groupby("track_id")[["x", "y"]].transform(lambda v: v.rolling(15, center=True, min_periods=1).median())
    return d


def onlookers(players, cam, fps, doubles):
    """(boxes,) True for people by the court who are not playing: line judges, ball kids, a coach behind the fence.
    Each side has two players (one in singles): those closest to the playing area. Whoever is one too many there for a
    good part of ten seconds is left out for all ten, so nobody flickers in and out."""
    out = np.zeros(len(players), bool)
    d = team_positions(players.assign(box=np.arange(len(players))), cam)
    if not len(d):
        return out
    beside = P["room_beside"] + (ALLEY if doubles else 0)
    away = (np.maximum((d.x - NET_X).abs() - NET_X - P["room_behind"], 0)
            + np.maximum(-d.y - beside, 0) + np.maximum(d.y - WID - beside, 0))
    d["away"] = away.groupby(d.track_id).transform(lambda v: v.rolling(31, center=True, min_periods=1).median())
    d["far"], d["part"] = d.x >= NET_X, d.frame // int(10 * fps)
    d["extra"] = (d.groupby(["frame", "far"]).away.rank(method="first") > (2 if doubles else 1)) & (d.away > 0)
    person = d.groupby(["track_id", "part", "far"])
    out[d.box[(person.extra.transform("mean") > 0.3) & (person.away.transform("median") > 0)]] = True
    return out


def _first_per_side(d, order, nframes):
    out = np.full((nframes, 2, 2), np.nan)
    d = d.assign(order=order)
    d = d[(d.frame >= 0) & (d.frame < nframes)].sort_values("order")
    for s, side in enumerate((d[d.x < NET_X], d[d.x >= NET_X])):
        out[:, s] = side.groupby("frame")[["x", "y"]].first().reindex(range(nframes)).to_numpy()
    return out


def _bridged(a):
    for s in (0, 1):
        a[:, s] = pd.DataFrame(a[:, s]).interpolate(limit=45, limit_direction="both").to_numpy()
    return a


def deepest(team, nframes):
    """(nframes, 2, 2): on each side the player furthest from the net, who serves or returns; nan where unseen."""
    out = _first_per_side(team, -(team.x - NET_X).abs(), nframes)
    for s in (0, 1):
        seen = np.isfinite(out[:, s])
        out[:, s] = np.where(seen, pd.DataFrame(out[:, s]).rolling(31, center=True, min_periods=1).median(), np.nan)
    out[:, 1, 0] = np.maximum(out[:, 1, 0], P["far_min_x"])
    return out


def partners(team, nframes):
    """(nframes, 2, 2): on each side the partner of the deepest player: distance from the net and place across the court;
    nan when only one player is seen."""
    team = team.assign(gap=(team.x - NET_X).abs())
    out = np.full((nframes, 2, 2), np.nan)
    for s, side in enumerate((team[team.x < NET_X], team[team.x >= NET_X])):
        g = side.sort_values("gap").groupby("frame")
        out[:, s] = g[["gap", "y"]].first()[g.size() > 1].reindex(range(nframes)).to_numpy()
    return out


def closest(team, nframes, f, px):
    """(nframes, 2, 2): on each side the player nearest to the ball in the picture, who hits it. f, px: the linked ball."""
    ball = pd.DataFrame(px, index=f).groupby(level=0).first().reindex(range(nframes)).interpolate(limit=15, limit_direction="both")
    u, v = ball.reindex(team.frame).to_numpy().T
    du = np.maximum(np.maximum(team.x1 - u, u - team.x2), 0)
    dv = np.maximum(np.maximum(team.y1 - v, v - team.y2), 0)
    off = np.hypot(du, 0.5 * dv) / (team.y2 - team.y1)
    return _bridged(_first_per_side(team, off.fillna(9.0 - (team.x - NET_X).abs() / 1e4), nframes))


def out_of_reach(players, cam, f, px, nframes):
    """(nframes, 2): how far the seen ball is in the picture from the nearest player at each end, in body heights; nan where
    either is not seen. f, px: the linked ball."""
    d = players.dropna(subset=["x1"])
    d = d.merge(pd.DataFrame(dict(frame=f, u=px[:, 0], v=px[:, 1])), on="frame")
    out = np.full((nframes, 2), np.nan)
    if len(d):
        feet = cam.ground(np.c_[(d.x1 + d.x2) / 2, d.y2])[:, 0]
        off = np.hypot(np.maximum(np.maximum(d.x1 - d.u, d.u - d.x2), 0), np.maximum(np.maximum(d.y1 - d.v, d.v - d.y2), 0))
        off = (off / np.maximum(d.y2 - d.y1, 1.0)).groupby([d.frame, np.where(feet < NET_X, 0, 1)]).min().unstack()
        out[:] = off.reindex(index=range(nframes), columns=[0, 1])
    return pd.DataFrame(out).rolling(5, center=True, min_periods=1).min().to_numpy()         # the seen moment closest to them


def out_of_sight(team, off, nframes):
    """(nframes, 2), doubles: only one of the partners is seen and the ball is out of reach of that one, so whoever hits it there
    is the other one, outside the picture. off: from out_of_reach."""
    seen = team.groupby([team.frame, np.where(team.x < NET_X, 0, 1)]).size().unstack()
    seen = seen.reindex(index=range(nframes), columns=[0, 1]).fillna(0).rolling(11, center=True, min_periods=1).max()
    near = pd.DataFrame(off).interpolate(limit=15, limit_direction="both").to_numpy()
    return (seen < 2).to_numpy() & (np.nan_to_num(near) > P["reach"])


def ball_arrays(ball):
    b = ball.dropna(subset=["pixel_x"])
    if "type" in b:
        b = b[b.type == "ball"]
    b = b.sort_values("frame").drop_duplicates("frame")
    f = b.frame.to_numpy().astype(int)
    px = b[["pixel_x", "pixel_y"]].to_numpy(float)
    # drop detections that sit still (lamps, spare balls): >= 8 hits within 4 px inside +-2 s
    keep = np.ones(len(f), bool)
    for i in range(len(f)):
        a, z = np.searchsorted(f, [f[i] - 60, f[i] + 60])
        if (np.abs(px[a:z] - px[i]).max(1) < 4).sum() >= 8:
            keep[i] = False
    f, px = f[keep], px[keep]
    return one_track(f, px)


def one_track(f, px):
    """Drop detections of a second object: where two moving tracks overlap in time, keep the longer one."""
    tracks, live = [], []
    for i in range(len(f)):
        best, bd = None, 1e9
        live = [k for k in live if f[i] - f[tracks[k][-1]] <= 6]
        for k in live:
            tr = tracks[k]
            j = tr[-1]
            df = f[i] - f[j]
            if len(tr) > 1:
                h = tr[-2]
                pred = px[j] + (px[j] - px[h]) / max(f[j] - f[h], 1) * df
                d, lim = np.linalg.norm(px[i] - pred), 35 + 22 * df
            else:
                d, lim = np.linalg.norm(px[i] - px[j]), 130 * df
            if d < lim and d < bd:
                best, bd = k, d
        if best is None:
            live.append(len(tracks))
            tracks.append([i])
        else:
            tracks[best].append(i)
    taken = np.zeros(int(f.max()) + 1 if len(f) else 1, bool)
    keep = np.zeros(len(f), bool)
    for tr in sorted(tracks, key=len, reverse=True):
        free = [i for i in tr if not taken[f[i]]]
        keep[free] = True
        if len(tr) >= 4:
            taken[f[tr[0]]:f[tr[-1]] + 1] = True
    return f[keep], px[keep]


def ball_size(c):
    return np.minimum(c.x2 - c.x1, c.y2 - c.y1).to_numpy(float)


def over_our_court(cam, px, size, alley=0.0):
    """Could a real tennis ball of this apparent size be above our court? A ball on the next court looks too small."""
    d, o = cam.rays(px), cam.pos
    lo, hi = np.zeros(len(d)), np.full(len(d), 1e9)
    for k, (a, b) in ((0, (-300, 2900)), (1, (-300 - alley, 1123 + alley)), (2, (0, 1000))):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (a - o[k]) / d[:, k], (b - o[k]) / d[:, k]
        lo, hi = np.maximum(lo, np.fmin(t1, t2)), np.minimum(hi, np.fmax(t1, t2))
    with np.errstate(divide="ignore", invalid="ignore"):
        small = size < 0.75 * (6.7 * cam.f / hi + P["border_px"])
        big = size > 2.2 * (6.7 * cam.f / np.maximum(lo, 200) + P["border_px"])
    return (hi > lo) & ~small & ~big


def candidate_boxes(cands, f, px, conf=0.12, k=5):
    """Per frame: the linked box (slot 0) plus the next most confident candidates that are not parked somewhere.
    Returns frames, (N,k,2) pixels, (N,k) valid, (N,) has a linked box."""
    c = cands[cands.confidence >= conf].dropna(subset=["pixel_x"]).sort_values(["frame", "confidence"],
                                                                             ascending=[True, False])
    cf = c.frame.to_numpy().astype(int)
    cp = c[["pixel_x", "pixel_y"]].to_numpy(float)
    cs = ball_size(c) if "x1" in c else np.full(len(c), np.nan)
    moving = np.ones(len(cf), bool)
    for i in range(len(cf)):
        a, z = np.searchsorted(cf, [cf[i] - 60, cf[i] + 61])
        if (np.abs(cp[a:z] - cp[i]).max(1) < 6).sum() >= 10:
            moving[i] = False
    cf, cp, cs = cf[moving], cp[moving], cs[moving]
    frames = np.union1d(f, cf)
    out = np.zeros((len(frames), k, 2))
    valid = np.zeros((len(frames), k), bool)
    linked = np.zeros(len(frames), bool)
    size = np.full((len(frames), k), np.nan)
    pos = np.searchsorted(frames, f)
    out[pos, 0], valid[pos, 0], linked[pos] = px, True, True
    used = valid.sum(1)
    for r, p, z in zip(np.searchsorted(frames, cf), cp, cs):
        if linked[r] and np.abs(out[r, 0] - p).max() < 8:
            if np.isnan(size[r, 0]):
                size[r, 0] = z
        elif used[r] < k:
            out[r, used[r]], valid[r, used[r]], size[r, used[r]] = p, True, z
            used[r] += 1
    return frames, out, valid, linked, size


def candidate_times(f, px, when):
    """Frames where an event could be: velocity jumps, ends of gaps, lowest image points, sparse filler.
    when: the true time of each picture, in frames (frame_timing)."""
    n = len(f)
    score = np.zeros(n)

    def side(i, idx):
        if len(idx) < 3:
            return None
        t = when[idx] - when[i]
        deg = 2 if len(idx) >= 5 else 1
        c = [np.polyfit(t, px[idx, k], deg) for k in (0, 1)]
        return np.array([c[0][-2], c[1][-2]]), np.array([c[0][-1], c[1][-1]])

    for i in range(n):
        a = side(i, np.arange(np.searchsorted(f, f[i] - 9), i + 1)[-7:])
        b = side(i, np.arange(i, np.searchsorted(f, f[i] + 10))[:7])
        if a and b:
            sp = 0.5 * (np.linalg.norm(a[0]) + np.linalg.norm(b[0]))
            score[i] = np.linalg.norm(a[0] - b[0]) / (0.25 * sp + 3.0) + np.linalg.norm(a[1] - b[1]) / 25
    cand = {}

    def add(fr, w):
        cand[int(fr)] = max(w, cand.get(int(fr), 0))

    for i in range(n):
        a, z = np.searchsorted(f, [f[i] - 3, f[i] + 4])
        if score[i] >= 0.8 and score[i] >= score[a:z].max():
            add(f[i], 1 + score[i])
        if 0 < i < n - 1 and px[i, 1] >= px[max(0, i - 4):i + 5, 1].max() and f[i] - f[i - 1] <= 4:
            add(f[i], 1.5)                                   # lowest point: a bounce looks like this
    for i in range(n - 1):
        g = f[i + 1] - f[i]
        if g >= 4:
            add(f[i] + 1, 1.2)
            add(f[i + 1] - 1, 1.2)
            if 6 <= g <= 45:
                add((f[i] + f[i + 1]) // 2, 1.0)
            if g >= 12:
                add(f[i] + 6, 0.8)
                add(f[i + 1] - 6, 0.8)
            if g >= 20:                       # a far serve is often first seen well after the hit
                add(f[i + 1] - 10, 0.8)
                add(f[i + 1] - int(P["early"]), 0.8)
    for k in (3, 6, 9, 12, 15, 18):              # the serve is hit before the ball is first seen
        add(f[0] - k, 0.8)
    for k in (0, 5, 10):                         # the last shot ends where the ball is lost, or lands soon after
        add(f[-1] + k, 0.8)
    # thin: keep the strongest within 1 frame
    times = sorted(cand)
    keep = []
    for t in times:
        if keep and t - keep[-1] <= 1:
            if cand[t] > cand[keep[-1]]:
                keep[-1] = t
        else:
            keep.append(t)
    fill = []
    for a, b in zip(keep, keep[1:]):
        if 12 < b - a <= 90:
            fill += list(range(a + 8, b - 5, 8))
    return np.array(sorted(keep + fill))


# ------------------------------------------------------------------ flight fitting (all pairs at once)
class Flights:
    """Linear fit: parameters p0(3), v0(3), extra vertical acceleration(1)."""

    def __init__(self, cam, boxes, fps, players, setups=None, at_net=(), servers=None, alley=0.0, late=None, off=None,
                 every=None):
        self.at_net = np.asarray(at_net, int)
        self.every = every                                   # frames and pixels of every box, also of balls lying still
        self.off = off                                       # from out_of_reach
        self.setups = setups
        f, px, valid, linked, size = boxes
        self.size = size
        self.cam, self.f, self.fps, self.pl = cam, f, fps, players
        self.when = f + (0.0 if late is None else late[f])    # true time of each picture, in frames (frame_timing)
        self.servers = players if servers is None else servers       # doubles: who serves is not who is near the ball
        self.alley = alley
        self.valid, self.linked = valid, linked
        self.px = px[:, 0]                                   # main box per frame (linked, else most confident)
        rm = cam.R @ np.diag([1.0, 1.0, -1.0])
        q = (px - cam.c) / cam.f
        u = q.copy()
        for _ in range(8):
            r2 = (u * u).sum(-1, keepdims=True)
            u = q / (1 + cam.k1 * r2 + cam.k2 * r2 * r2)
        self.nk = rm[[0, 1]][None, None] - u[..., None] * rm[2]                            # (N,K,2,3)
        t = cam.tvec
        self.rhsk = u * t[2] - t[:2]                                                        # (N,K,2)
        self.n, self.rhs = self.nk[:, 0], self.rhsk[:, 0]
        self.d_row, self.d_off = rm[2], t[2]

    def solve(self, fa, fb, ta, tb):
        """fa, fb: start/end frames (M,); ta, tb: node types (M,). Returns dict of per-flight arrays."""
        M = len(fa)
        lo = np.searchsorted(self.f, fa)
        hi = np.searchsorted(self.f, fb, side="right")
        L = max(int((hi - lo).max()), 1)
        idx = lo[:, None] + np.arange(L)[None]
        mask = idx < hi[:, None]
        idx = np.where(mask, idx, 0)
        t = (self.when[idx] - fa[:, None]) / self.fps
        T = (fb - fa) / self.fps
        n = self.n[idx]                                           # (M,L,2,3)
        A = np.concatenate([n, n * t[:, :, None, None], (n[..., 2] * (0.5 * t[:, :, None] ** 2))[..., None]], -1)
        rhs0 = self.rhs[idx]

        pr_row, pr_val, pr_sig, pr_on = self._priors(fa, fb, ta, tb, T)     # linear priors (M,K,...)

        # a rough flight from the event labels: where along the court the ball is at each frame
        xa, xb = self._guess(fa, ta, None), None
        xb = self._guess(fb, tb, xa + np.where(np.isin(ta, (SN, HN, BF)), 1.0, -1.0) * 1500 * T)
        xg = xa[:, None] + (xb - xa)[:, None] * t / np.maximum(T, 1e-3)[:, None]

        acc = np.zeros((M, 3))
        acc[:, 2] = -G
        f0 = self.cam.f / P["sig_px"]
        dep = np.maximum((xg - self.cam.pos[0]), 300.0)
        ps = pr_on / pr_sig
        Ap = pr_row[..., :7] * ps[..., None]
        Np = np.einsum("mrk,mrl->mkl", Ap, Ap, optimize=True) + np.eye(7) * 1e-9

        def prior_rhs():
            off = 0.5 * np.einsum("mkc,mc->mk", pr_row[..., :3], acc) * pr_row[..., 7] ** 2
            off = np.where(pr_row[..., 8] > 0, 0, off)
            return np.einsum("mrk,mr->mk", Ap, (pr_val - off) * ps, optimize=True)

        def path(theta):
            pos = theta[:, None, :3] + theta[:, None, 3:6] * t[..., None] + 0.5 * acc[:, None] * t[..., None] ** 2
            pos[..., 2] += 0.5 * theta[:, None, 6] * t ** 2
            return pos

        def drag(theta):
            vm = theta[:, 3:6] + acc * (T[:, None] / 2)
            d = -K_DRAG * np.linalg.norm(vm, axis=1, keepdims=True) * vm
            return np.array([0, 0, -G]) + d

        # which linked boxes belong to one flight: robust quadratic in the image itself
        lk = self.linked[idx] & mask
        px = self.px[idx]
        B = np.stack([np.ones_like(t), t, t * t], -1)
        wq = lk.astype(float)
        for it in range(5):
            BW = B * wq[..., None]
            Nq = np.einsum("mlk,mlj->mkj", BW, B, optimize=True) + np.diag([1e-6, 1e-3, 1e-1])
            coef = np.linalg.solve(Nq, np.einsum("mlk,mlc->mkc", BW, px, optimize=True))
            dq = np.linalg.norm(np.einsum("mlk,mkc->mlc", B, coef) - px, axis=2)
            wq = lk / (1 + (dq / (120.0, 80.0, 50.0, 35.0, 30.0)[it]) ** 4)
        # start: linear (algebraic) fit of those with the rough depth
        sw = wq * f0 / dep
        Aw = (A * sw[:, :, None, None]).reshape(M, -1, 7)
        bw = ((rhs0 - np.einsum("mlkc,mc->mlk", n, acc) * (0.5 * t ** 2)[:, :, None]) * sw[:, :, None]).reshape(M, -1)
        Ax = np.zeros((M, L, 7))
        Ax[..., 0], Ax[..., 3] = 1, t
        sx = mask / 700.0
        Ax *= sx[..., None]
        bx = (xg - 0.5 * acc[:, :1] * t ** 2) * sx
        Aa = np.concatenate([Aw, Ax], 1)
        ba = np.concatenate([bw, bx], 1)
        N = np.einsum("mrk,mrl->mkl", Aa, Aa, optimize=True) + Np
        r = np.einsum("mrk,mr->mk", Aa, ba, optimize=True) + prior_rhs()
        theta = np.linalg.solve(N, r[..., None])[..., 0]

        def residual(theta):
            pos = path(theta)
            d = pos @ self.d_row + self.d_off
            dc = np.maximum(d, 250.0)
            ek = (np.einsum("mljkc,mlc->mljk", nk, pos) - rhsk) * (self.cam.f / dc)[..., None, None]     # pixels
            dk = np.where(vk, np.linalg.norm(ek, axis=-1) + extra, 1e6)
            j = dk.argmin(-1)[..., None, None]
            e = np.take_along_axis(ek, j, 2)[:, :, 0]
            nsel[...] = np.take_along_axis(nk, j[..., None], 2)[:, :, 0]
            zsel[...] = np.take_along_axis(zk, j[..., 0], 2)[:, :, 0]
            return pos, d, dc, e, dk

        nk, rhsk, vk = self.nk[idx], self.rhsk[idx], self.valid[idx]
        extra = np.where(lk[..., None], np.r_[0.0, np.full(vk.shape[-1] - 1, 6.0)], 0.0)     # prefer the linked box
        nsel = n.copy()
        zk = self.size[idx]
        zsel = zk[:, :, 0].copy()
        drow = np.concatenate([np.broadcast_to(self.d_row, (M, L, 3)), self.d_row * t[..., None], (self.d_row[2] * 0.5 * t ** 2)[..., None]], -1)

        # Gauss-Newton on the real pixel error
        for it in range(4):
            acc = drag(theta)
            pos, d, dc, e, _ = residual(theta)
            dist = np.linalg.norm(e, axis=2)
            w = mask * (d > 250) / (1 + (dist / (P["sig_px"] * (4.0 if it < 2 else 1.7))) ** 2)
            np_ = nsel - (e / self.cam.f)[..., None] * self.d_row          # derivative rows at the projected point
            J = np.concatenate([np_, np_ * t[:, :, None, None], (np_[..., 2] * (0.5 * t[:, :, None] ** 2))[..., None]], -1)
            s = np.sqrt(w) * f0 / dc
            J = (J * s[:, :, None, None]).reshape(M, -1, 7)
            res = (e / P["sig_px"] * np.sqrt(w)[..., None]).reshape(M, -1)
            if P["size_sig"] > 0:
                ok = np.isfinite(zsel)
                looks = P["size_a"] * 2 * R_BALL * self.cam.f / dc
                wz = np.sqrt(w * ok) / P["size_sig"]
                ez = (np.where(ok, zsel, 0.0) - looks - P["size_b"]) * wz
                wz = wz * looks / dc
                ez = ez / np.sqrt(1 + (ez / 1.0) ** 2)
                J = np.concatenate([J, drow * wz[..., None]], 1)
                res = np.concatenate([res, ez], 1)
            N = np.einsum("mrk,mrl->mkl", J, J, optimize=True) + Np
            g = prior_rhs() - np.einsum("mkl,ml->mk", Np, theta) - np.einsum("mrk,mr->mk", J, res, optimize=True)
            lm = np.eye(7) * N * (0.03 if it < 2 else 0.003)
            theta = theta + np.linalg.solve(N + lm, g[..., None])[..., 0]
        pos, d, dc, e, dk = residual(theta)
        dist = np.where(d > 250, np.linalg.norm(e, axis=2), 999.0)
        # best support in each frame: the linked box counts fully, another candidate a bit less
        worth = np.where(lk[..., None] & (np.arange(vk.shape[-1]) == 0), 1.0, 0.75)
        frame_gain = (worth * (1 - np.minimum((np.where(d[..., None] > 250, dk, 1e6) / P["tau"]) ** 2, 1.5))).max(-1)
        frame_gain = np.where(lk, frame_gain, np.maximum(frame_gain, -P["miss"]))
        acc[:, 2] += theta[:, 6]
        # one number per flight: how much bigger the ball looks than at that distance (px)
        ok = np.isfinite(zsel) & (np.linalg.norm(e, axis=2) < P["tau"]) & mask
        looks = P["size_a"] * 2 * R_BALL * self.cam.f / np.maximum(d, 100) + P["size_b"]
        self.size_off = np.where(ok, np.where(ok, zsel, 0) - looks, 0).sum(1) / np.maximum(ok.sum(1), 1)
        self.size_n = ok.sum(1)
        return dict(theta=theta, acc=acc, T=T, frame_gain=frame_gain * mask, mask=mask, N=N,
                    pr=(pr_row, pr_val, pr_sig, pr_on))

    def _guess(self, frames, types, other):
        """Rough position along the court of a ball at an event of this type."""
        fr = np.clip(frames, 0, len(self.pl) - 1)
        out = np.zeros(len(fr))
        for pl, serve, side, unseen, fwd in ((self.servers, SN, 0, -100.0, 40), (self.servers, SF, 1, 2480.0, -40),
                                             (self.pl, HN, 0, -100.0, 40), (self.pl, HF, 1, 2480.0, -40)):
            x = pl[fr, side, 0]
            out = np.where(types == serve, np.where(np.isfinite(x), x, unseen) + fwd, out)
        for ground, x in ((BN, 600.0), (BF, 1800.0), (DN, 800.0), (DF, 2000.0)):
            out = np.where(types == ground, x, out)
        out = np.where(types == NT, NET_X, out)
        if other is not None:
            out = np.where(types == EN, np.clip(other, -300, 2700), out)
        return out

    def _priors(self, fa, fb, ta, tb, T):
        """Rows [7 coefficients, tau, is_velocity] on the parameters; off-term uses tau."""
        M = len(fa)
        K = 16
        row = np.zeros((M, K, 9))
        val = np.zeros((M, K))
        sig = np.ones((M, K))
        on = np.zeros((M, K))

        def pos(k, c, tau, v, s, where):
            row[where, k, c] = 1
            row[where, k, 3 + c] = tau[where]
            if c == 2:
                row[where, k, 6] = 0.5 * tau[where] ** 2
            row[where, k, 7] = tau[where]
            val[where, k] = v[where] if np.ndim(v) else v
            sig[where, k] = s
            on[where, k] = 1

        every = np.ones(M, bool)
        zero = np.zeros(M)
        # weak priors
        for k, (c, v, s) in enumerate(((0, NET_X, 2000), (1, 411, 700), (2, 130, 250))):
            pos(k, c, zero, v, s, every)
        for k, c in enumerate((3, 4, 5, 6)):
            row[:, 3 + k, c] = 1
            row[:, 3 + k, 8] = 1
            sig[:, 3 + k] = 2500 if c < 6 else 250
            on[:, 3 + k] = 1
        for slot, types, frames, tau in ((7, ta, fa, zero), (10, tb, fb, T)):
            for side, serve, hit in ((0, SN, HN), (1, SF, HF)):
                at = np.clip(frames, 0, len(self.pl) - 1)
                pl = np.where((types == serve)[:, None], self.servers[at, side], self.pl[at, side])
                seen = np.isfinite(pl[:, 0])
                px = np.where(seen, pl[:, 0], -100.0 if side == 0 else 2480.0)
                py = np.where(seen, pl[:, 1], 411.0)
                fwd = 40.0 if side == 0 else -40.0
                for typ, z, sz, sx, sy in ((hit, 110.0, 60.0, 90.0 if side == 0 else 180.0, 100.0),
                                           (serve, 265.0, 30.0, 70.0 if side == 0 else 160.0, 70.0)):
                    wh = (types == typ) & seen
                    at = px + fwd if typ != serve or side == 0 else np.maximum(px + fwd, P["far_serve_x"] + fwd)
                    pos(slot, 0, tau, at, sx, wh)
                    pos(slot + 1, 1, tau, py, sy, wh)
                    wh2 = (types == typ) & ~seen
                    pos(slot, 0, tau, px, 400, wh2)
                    pos(slot + 1, 1, tau, py, 300, wh2)
                    pos(slot + 2, 2, tau, z, sz, types == typ)
            pos(slot + 2, 2, tau, R_BALL, 6.0, np.isin(types, NEAR_GROUND + FAR_GROUND))
            pos(slot, 0, tau, NET_X, 12.0, types == NT)
            pos(slot + 2, 2, tau, 55.0, 35.0, types == NT)
        return row, val, sig, on

    def score(self, fa, fb, ta, tb):
        """Solve and score. Returns (score, start pos, end pos, start vel, end vel, sigma of start/end XY)."""
        s = self.solve(fa, fb, ta, tb)
        size_pen = P["size_w"] * np.minimum((self.size_off / P["size_tol"]) ** 2, 9) * np.minimum(self.size_n / 6, 1)
        th, acc, T, mask = s["theta"], s["acc"], s["T"], s["mask"]
        nd = (s["frame_gain"] > 0).sum(1)
        gain = s["frame_gain"].sum(1)
        gain -= P["miss"] * np.maximum(fb - fa + 1 - nd, 0)
        p0, v0 = th[:, :3], th[:, 3:6]
        p1 = p0 + v0 * T[:, None] + 0.5 * acc * T[:, None] ** 2
        v1 = v0 + acc * T[:, None]
        row, val, sig, on = s["pr"]
        # priors of the two endpoints only
        full = np.einsum("mkj,mj->mk", row[..., :7], th)
        base = np.array([0, 0, -G])
        a_nominal = acc.copy()
        a_nominal[:, 2] -= th[:, 6]
        full += 0.5 * np.einsum("mkc,mc->mk", row[..., :3], a_nominal) * row[..., 7] ** 2 * (row[..., 8] == 0)
        chi = np.minimum(((full - val) / sig) ** 2, 16.0) * on
        pen = P["prior_w"] * chi[:, 7:].sum(1) + 0.5 * np.minimum((th[:, 6] / 300) ** 2, 9)

        pen += size_pen
        tt = np.linspace(0, 1, 15)[None] * T[:, None]
        x = p0[:, :1] + v0[:, :1] * tt + 0.5 * acc[:, :1] * tt ** 2
        z = p0[:, 2:] + v0[:, 2:] * tt + 0.5 * acc[:, 2:] * tt ** 2
        pen += np.minimum(np.maximum(-10 - z.min(1), 0) / 15, 8)           # under the ground
        pen += np.minimum(np.maximum(z.max(1) - 900, 0) / 100, 6)
        # net: where x crosses the net the ball must be above the tape
        cross = (x[:, :-1] - NET_X) * (x[:, 1:] - NET_X) < 0
        k = cross.argmax(1)
        r = np.arange(len(k))
        frac = (NET_X - x[r, k]) / np.where(cross.any(1), x[r, k + 1] - x[r, k], 1)
        yc = p0[:, 1] + v0[:, 1] * (tt[r, k] + frac * (tt[r, k + 1] - tt[r, k]))
        zc = z[r, k] + frac * (z[r, k + 1] - z[r, k])
        low = np.where(cross.any(1), np.maximum(court_camera.net_height(yc) - 8 - zc, 0), 0)
        pen += np.where(tb == NT, 0, np.minimum(low / 10, 8))
        speed = np.linalg.norm(v0, axis=1)
        pen += np.minimum(np.maximum(speed - 5500, 0) / 500, 8)
        # directions
        fwd0 = np.where((ta == SN) | (ta == HN), 1, np.where((ta == SF) | (ta == HF), -1, 0))
        fwd0 = np.where(ta == BF, 1, np.where(ta == BN, -1, fwd0))       # after a bounce it keeps going
        pen += np.where(fwd0 != 0, np.minimum(np.maximum(300 - v0[:, 0] * fwd0, 0) / 150, 8), 0)
        up, down = (np.where(np.isin(types, DEAD), 80, np.where((types == BN) | (types == BF), 150, -1e9)) for types in (ta, tb))
        pen += np.minimum(np.maximum(up - v0[:, 2], 0) / 80, 8) + np.minimum(np.maximum(down + v1[:, 2], 0) / 80, 8)
        # a bounce is on the side its label says, not far outside the court
        for types, pts in ((ta, p0), (tb, p1)):
            isb = np.isin(types, NEAR_GROUND + FAR_GROUND)
            wrong = np.where(np.isin(types, NEAR_GROUND), pts[:, 0] - NET_X, NET_X - pts[:, 0])
            beyond = np.where(np.isin(types, DEAD), 750, 250)
            wide = beyond + self.alley
            out = (np.maximum(-pts[:, 0] - beyond, 0) + np.maximum(pts[:, 0] - COURT_L - beyond, 0)
                   + np.maximum(-pts[:, 1] - wide, 0) + np.maximum(pts[:, 1] - COURT_W - wide, 0))
            pen += np.where(isb, np.minimum(np.maximum(wrong, 0) / 40, 8) + np.minimum(out / 50, 8), 0)
        sc = gain - pen - 3.0 - np.where(tb == NT, 5.0, 0)
        sc[(nd < 3) | (~np.isin(ta, NEAR_GROUND + FAR_GROUND) & (nd < 4))] = -1e9
        sc[~np.isfinite(sc)] = -1e9
        # uncertainty of the end position (for landing spots)
        cov = np.linalg.inv(s["N"])
        J = np.zeros((len(T), 2, 7))
        J[:, 0, 0] = J[:, 1, 1] = 1
        J[:, 0, 3] = J[:, 1, 4] = T
        se = np.sqrt(np.maximum(np.einsum("mij,mjk,mik->mi", J, cov, J), 0))
        s0 = np.sqrt(np.maximum(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1), 0))
        return sc.astype(np.float32), p0, p1, v0, v1, s0, se, gain


# ------------------------------------------------------------------ decoding
BATCH = 300        # pairs of times solved together
SIZE_SAMPLE, SIZE_MIN = 3000, 300          # balls looked at to measure how big the ball looks, and needed for it
SOLVED = ("sc", "p0", "p1", "v0", "v1", "s0", "se", "gain")


def time_pairs(times, fps):
    """Every start and end a flight could have, shortest flights first."""
    ia, ib = [], []
    for i in range(len(times)):
        j = i + 1
        while j < len(times) and times[j] - times[i] <= P["max_span"] * fps:
            if times[j] - times[i] >= 5:
                ia.append(i)
                ib.append(j)
            j += 1
    ia, ib = np.array(ia, int), np.array(ib, int)
    order = np.argsort(times[ib] - times[ia], kind="stable")
    return ia[order], ib[order]


def solve_batch(fl, times, s):
    """Pairs s to s + BATCH, each as every kind of flight."""
    a, b = (v[s:s + BATCH] for v in time_pairs(times, fl.fps))
    nk = len(PAIRS)
    ta, tb = np.array(PAIRS).T
    out = fl.score(np.repeat(times[a], nk), np.repeat(times[b], nk), np.tile(ta, len(a)), np.tile(tb, len(a)))
    return {k: v.reshape(len(a), nk, *v.shape[1:]) for k, v in zip(SOLVED, out)}


def _joined(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in SOLVED}


def _heard_bonus(times, heard):
    """(time, kind) what the sound adds to an event"""
    out = np.zeros((len(times), len(NAMES)))
    if heard is not None:
        now = heard[np.clip(np.round(times).astype(int), 0, len(heard) - 1)]
        near, far, near_bounce, far_bounce = np.clip(now, -P["sound_max"], P["sound_max"]).T
        out[:, :BF + 1] = P["sound_w"] * np.stack([near, far, near, far, near_bounce, far_bounce], 1)
    return out


def _play_bonus(times, pairs, fps, play):
    """(pair, kind) what the look of the players adds to a flight: a point is on all the way, and somebody hits at its end"""
    ia, ib = pairs
    ta, tb = np.array(PAIRS).T
    if play is None:
        return 0.0
    now = np.clip(np.round(times).astype(int), 0, len(play) - 1)
    on, near, far = np.clip(play, -P["play_max"], P["play_max"]).T
    so_far = np.concatenate([[0], np.cumsum(on)])[now] / fps
    out = P["play_s"] * (so_far[ib] - so_far[ia])[:, None] * ~(np.isin(ta, DEAD) | np.isin(tb, DEAD))
    for kind, swing in ((HN, near), (HF, far)):
        out = out + P["play_event"] * (on + swing)[now][ib][:, None] * (tb == kind)
    return out


def decode_chunk(fl, times, S, heard=None, play=None):
    """Best sequence of rallies over one stretch of continuous ball data. S: its solved flights, from solve_batch.
    heard: per frame what the sound says (hit_sounds). play: per frame what the look of the players says (play_judge)."""
    n = len(times)
    fps = fl.fps
    ia, ib = time_pairs(times, fps)
    if not len(ia):
        return []
    npair, nk = len(ia), len(PAIRS)
    ta, tb = np.array(PAIRS).T
    S = dict(S)
    S["sc"] = S["sc"] + _play_bonus(times, (ia, ib), fps, play) + 3.0 - P["c_event"] + np.where(tb == NT, 5.0 - P["c_net"], 0)[None]
    span = (times[ib] - times[ia])[:, None]
    count = np.concatenate([[0], np.cumsum(fl.linked)])
    seen = count[np.searchsorted(fl.f, times[ib] - 1)] - count[np.searchsorted(fl.f, times[ia] + 2)]
    hidden = ((S["sc"] < -1e8) & (seen[:, None] <= 3) & (((ta == BN) & (tb == HN)) | ((ta == BF) & (tb == HF)))[None]
              & (span <= P["hidden_s"] * fps) & np.isfinite(S["p1"]).all(2))
    S["sc"] = np.where(hidden, -P["miss"] * span - P["c_hidden"] - P["c_event"], S["sc"])
    slow = np.clip((P["slow_serve"] - np.linalg.norm(S["v0"], axis=2)) / 500, 0, 1)
    S["sc"] = S["sc"] - P["c_slow_serve"] * slow * ((ta == SN) | (ta == SF))
    ahead = S["v0"][..., 0] * np.where(ta == HN, 1, -1)
    S["sc"] = S["sc"] - P["c_backward"] * np.clip((-150 - ahead) / 200, 0, 1) * ((ta == HN) | (ta == HF))
    S["sc"] = S["sc"] - P["c_at_tape"] * ((np.abs(S["p0"][..., 0] - NET_X) < P["at_tape"]) & (tb == NT)[None])
    S["sc"] = S["sc"] - P["c_over_tape"] * (_over_tape(fl, times)[ib][:, None] & (tb == NT)[None])
    if fl.off is not None:
        far_off = np.nan_to_num(fl.off[np.clip(times, 0, len(fl.off) - 1)][ib])
        unreached = P["c_reach"] * np.clip((far_off - P["reach"]) / (P["no_reach"] - P["reach"]), 0, 1)
        S["sc"] = S["sc"] - unreached[:, :1] * (tb == HN) - unreached[:, 1:] * (tb == HF)
    bonus = _heard_bonus(times, heard)
    S["sc"] = S["sc"] + bonus[ib][:, tb] + np.where((ta == SN) | (ta == SF), bonus[ia][:, ta], 0)

    into = [[] for _ in range(n)]      # pairs ending at node
    outof = [[] for _ in range(n)]
    for q in range(npair):
        into[ib[q]].append(q)
        outof[ia[q]].append(q)
    into = [np.array(v, int) for v in into]

    best = np.full((npair, nk), -1e18)
    back = np.full((npair, nk, 2), -1, int)          # previous (pair, kind); (-1, idle node) at a rally start;
                                                     # (-2, node) where the rally goes on after a lost shot
    idle_best, idle_node = 0.0, -1                   # best total of finished rallies before now
    finished = [(0.0, None)] * n                     # per node: (total, (pair,kind)) of a rally ending there
    over = np.repeat(times[ib][:, None], nk, axis=1)     # when the point was over, for a rally that ends with this flight
    resting = []                                     # finished rallies: (from when the next serve may come, node)
    serve_bonus = _toss_bonus(fl, times)
    if fl.setups is not None:
        serve_bonus = serve_bonus * P["toss_w"] + _setup_bonus(fl.setups, times)
    term_cost = np.array([P["c_hit_end"] if b in (HN, HF) else 0 for a, b in PAIRS])
    kinds_from = {t: np.where(ta == t)[0] for t in NEXT}
    kinds_to = {t: np.where(tb == t)[0] for t in range(len(NAMES))}

    for i in range(n):
        # rallies that ended long enough ago can be followed by a new serve
        for start, node in resting:
            if start <= times[i] and finished[node][0] > idle_best:
                idle_best, idle_node = finished[node][0], node
        resting = [w for w in resting if w[0] > times[i]]
        # best rally ending at node i (all pairs into i are done)
        if len(into[i]):
            v = best[into[i]] - term_cost[None]
            k = np.unravel_index(np.argmax(v), v.shape)
            if v[k] > finished[i][0]:
                finished[i] = (float(v[k]), (int(into[i][k[0]]), int(k[1])))
                resting.append((max(over[finished[i][1]] + P["rest_s"] * fps, times[i]), i))
        if not len(outof[i]):
            continue
        q_out = np.array(outof[i])
        a = np.searchsorted(times, times[i] - P["lost_s"] * fps)
        ends = {j: PAIRS[finished[j][1][1]][1] for j in range(a, i) if finished[j][1] is not None}
        lost = {t: max((j for j, e in ends.items() if e in (HN, HF, EN) and e != t), key=lambda j: finished[j][0],
                       default=None) for t in (HN, HF)}          # not after a bounce or a net: that shot was seen to the end
        for t, kf in kinds_from.items():
            if t in (SN, SF):
                start = idle_best - P["c_rally"] + serve_bonus[i, 0 if t == SN else 1]
                v = start + S["sc"][np.ix_(q_out, kf)]
                cur = best[np.ix_(q_out, kf)]
                up = v > cur
                for a, b in zip(*np.nonzero(up)):
                    best[q_out[a], kf[b]] = v[a, b]
                    back[q_out[a], kf[b]] = (-1, idle_node)
                continue
            if lost.get(t) is not None:
                v = finished[lost[t]][0] - P["c_lost"] + S["sc"][np.ix_(q_out, kf)]
                for a, b in zip(*np.nonzero(v > best[np.ix_(q_out, kf)])):
                    best[q_out[a], kf[b]] = v[a, b]
                    back[q_out[a], kf[b]] = (-2, lost[t])
            kt = kinds_to[t]
            if not len(into[i]) or not len(kt):
                continue
            qi = into[i]
            prev = best[np.ix_(qi, kt)].ravel()
            alive = np.nonzero(prev > -1e8)[0]
            if not len(alive):
                continue
            alive = alive[np.argsort(prev[alive])[::-1][:60]]
            a_q, a_k = qi[alive // len(kt)], kt[alive % len(kt)]
            prev = prev[alive]
            sc = S["sc"][np.ix_(q_out, kf)]                                    # (O,K)
            pe, ve = S["p1"][a_q, a_k], S["v1"][a_q, a_k]                      # (I,3)
            ps, vs = S["p0"][np.ix_(q_out, kf)], S["v0"][np.ix_(q_out, kf)]    # (O,K,3)
            d = (ps[None] - pe[:, None, None]) / _join_sigma(t)
            cost = 0.5 * np.minimum((d ** 2).sum(-1), 12.0)                    # (I,O,K)
            if t in NEAR_GROUND + FAR_GROUND:
                vz_in, vz_out = ve[:, None, None, 2], vs[None, ..., 2]
                ratio = vz_out / np.minimum(vz_in, -50) * -1
                cost += np.minimum(((ratio - 0.72) / 0.22) ** 2, 9) * 0.4
                hin, hout = ve[:, None, None, :2], vs[None, ..., :2]
                ni, no = np.linalg.norm(hin, axis=-1), np.linalg.norm(hout, axis=-1)
                cos = (hin * hout).sum(-1) / (ni * no + 1e-6)
                cost += np.minimum(np.maximum(0.9 - cos, 0) * 8, 6)
                cost += np.minimum(((no / (ni + 1e-6) - 0.68) / 0.22) ** 2, 9) * 0.4
                unseen = hidden[np.ix_(q_out, kf)]
                if unseen.any():                     # no flight to compare: could the ball have got to the player?
                    gone = S["p1"][np.ix_(q_out, kf)][None, ..., :2] - pe[:, None, None, :2]
                    speed = np.linalg.norm(gone, axis=-1) * fps / span[q_out]
                    reach = np.clip((speed - P["hidden_speed"]) / 200, 0, 12)
                    cost = np.where(unseen, reach, cost)
            v = prev[:, None, None] - cost
            arg = v.argmax(0)
            v = v.max(0) + sc
            for a, b in zip(*np.nonzero((v > best[np.ix_(q_out, kf)]) & (sc > -1e8))):
                best[q_out[a], kf[b]] = v[a, b]
                came = back[q_out[a], kf[b]] = (a_q[arg[a, b]], a_k[arg[a, b]])
                if tb[kf[b]] in DEAD:
                    over[q_out[a], kf[b]] = over[came] if t in DEAD else times[i]
    # ---- trace back from the best final total
    node = max(range(n), key=lambda i: finished[i][0])
    rallies = []
    while node >= 0 and finished[node][1] is not None:
        q, k = finished[node][1]
        segs = []
        while True:
            segs.append((q, k))
            pq, pk = back[q, k]
            if pq == -2:
                pq, pk = finished[pk][1]
            elif pq < 0:
                node = pk
                break
            q, k = pq, pk
        rallies.append([dict(fa=int(times[ia[q]]), fb=int(times[ib[q]]), ta=PAIRS[k][0], tb=PAIRS[k][1],
                             hidden=bool(hidden[q, k]),
                             **{m: S[m][q, k] for m in ("p0", "p1", "v0", "v1", "s0", "se", "gain", "sc")})
                        for q, k in segs[::-1]])
    return rallies[::-1]


def _over_tape(fl, times):
    """Is the ball seen above the net's tape shortly after each time? Then the net did not stop it then."""
    y = np.linspace(-91.0 - fl.alley, COURT_W + fl.alley + 91.0, 25)
    tape = fl.cam.project(np.c_[np.full(25, NET_X), y, court_camera.net_height(y)])[0]
    order = np.argsort(tape[:, 0])
    above = fl.px[:, 1] < np.interp(fl.px[:, 0], tape[order, 0], tape[order, 1]) - 12
    a = np.searchsorted(fl.f, np.asarray(times) + int(0.1 * fl.fps))
    z = np.searchsorted(fl.f, np.asarray(times) + int(0.8 * fl.fps))
    seen = np.r_[0, np.cumsum(above)]
    return seen[z] - seen[a] >= 4


def frames_at_net(cam, cands, conf=0.15, alley=0.0):
    """Frames with a ball low at the net, where the net drops it."""
    c = cands[cands.confidence >= conf].dropna(subset=["pixel_x"]).sort_values("frame")
    y = np.linspace(-91.0 - alley, COURT_W + alley + 91.0, 25)
    foot = cam.project(np.c_[np.full(25, NET_X), y, np.zeros(25)])[0]
    tape = cam.project(np.c_[np.full(25, NET_X), y, court_camera.net_height(y)])[0]
    f, px = c.frame.to_numpy(int), c[["pixel_x", "pixel_y"]].to_numpy(float)
    order = np.argsort(foot[:, 0])
    low = np.interp(px[:, 0], foot[order, 0], foot[order, 1], left=np.nan, right=np.nan)
    order = np.argsort(tape[:, 0])
    high = np.interp(px[:, 0], tape[order, 0], tape[order, 1], left=np.nan, right=np.nan)
    with np.errstate(invalid="ignore"):
        at = (px[:, 1] > high + 0.2 * (low - high)) & (px[:, 1] < low + 0.6 * (low - high))
    return np.unique(f[at])


def _every_box(cands, conf=config.BALL_KEEP_CONF):
    """(frames, pixels) of every ball box, in order"""
    c = cands[cands.confidence >= conf].dropna(subset=["pixel_x"]).sort_values("frame", kind="stable")
    return c.frame.to_numpy(int), c[["pixel_x", "pixel_y"]].to_numpy(float)


def seen_at_net(at_net, frame, fps):
    """In how many frames of the next 1.5 s is a ball low at the net?"""
    a, z = np.searchsorted(at_net, [frame + 2, frame + int(1.5 * fps)], "right")
    return z - a


def stayed_on_own_side(fl, side, frame, x, y):
    """Does the ball that "landed" just past the net then lie on the hitter's own side of it? Then it hit the net and
    dribbled down. A ball lying at the near side shows below the foot of the net in the picture, one behind it above.
    Balls that lay there before, from a missed serve for example, do not count."""
    if fl.every is None or not -1 < (x - NET_X) * (1 if side == "near" else -1) < P["own_past"]:
        return False
    f, px = fl.every
    pos, last, path = fl.cam.project([[x, y, R_BALL]])[0][0], frame, []
    old = px[slice(*np.searchsorted(f, [frame - 2 * fl.fps, frame - 0.3 * fl.fps]))]
    a, z = np.searchsorted(f, [frame, int(frame + 1.6 * fl.fps) + 1])
    for t in np.unique(f[a:z]):
        k = np.arange(*np.searchsorted(f, [t, t + 1]))
        lay = (np.linalg.norm(px[k][:, None] - old, axis=2) < P["own_still"]).sum(1) >= 3
        off = np.where(lay, np.inf, np.linalg.norm(px[k] - pos, axis=1))
        if off.min() < min(60 + 45 * (t - last), 400):
            pos, last = px[k[off.argmin()]], t
            if t > frame + 0.1 * fl.fps:
                path.append((t, *pos))
    if len(path) < P["own_boxes"]:
        return False
    path = np.array(path)
    if np.linalg.norm(path[-1, 1:] - path[0, 1:]) > P["own_speed"] * max((path[-1, 0] - path[0, 0]) / fl.fps, 0.1):
        return False
    line = fl.cam.project(np.c_[np.full(41, NET_X), np.linspace(-300, COURT_W + 300, 41), np.zeros(41)])[0]
    order = np.argsort(line[:, 0])
    below = path[:, 2] - np.interp(path[:, 1], line[order, 0], line[order, 1])
    return (below > -6).mean() > P["own_side"] if side == "near" else bool((below < 0).all())


def _join_sigma(t):
    """How far apart two flights may be where they meet (cm)."""
    if t in NEAR_GROUND + FAR_GROUND:
        return np.array([90.0, 45.0, 12.0])
    return np.array([130.0, 70.0, 60.0])


def _setup_bonus(setups, times):
    """Players standing in serve formation say when a point starts and who serves (serve_formation)."""
    out = np.full((len(times), 2), -P["no_setup"])
    for a, z, side in setups:
        m = (times >= a) & (times <= z + P["setup_after"])
        k = 0 if side == "near" else 1
        out[m, k] = np.maximum(out[m, k], P["setup"])
    return out


def _toss_bonus(fl, times):
    """A serve is preceded by a toss: the ball going up, slowly across, above the server."""
    out = np.zeros((len(times), 2))
    for i, t in enumerate(times):
        a, z = np.searchsorted(fl.f, [t - int(1.0 * fl.fps), t + 1])
        if z - a < 4:
            out[i] = -6.0
            continue
        p = fl.px[a:z]
        dy = p[0, 1] - p[:, 1].min()
        dx = np.ptp(p[:, 0])
        for side in (0, 1):
            pl = fl.servers[min(t, len(fl.pl) - 1), side]
            if not np.isfinite(pl[0]):
                continue
            behind = fl.setups is not None or (pl[0] < 60 if side == 0 else pl[0] > COURT_L - 100)
            u = fl.cam.project([[pl[0], pl[1], 150]])[0][0][0]
            close = np.abs(np.median(p[:, 0]) - u) < (350 if side == 0 else 130)
            toss = dy > (120 if side == 0 else 35) and dx < (260 if side == 0 else 110)
            out[i, side] = (4.0 if behind else -12.0) + (6.0 if toss and close else -3.0)
        for side in (0, 1):
            pl = fl.servers[min(t, len(fl.pl) - 1), side]
            if not np.isfinite(pl[0]):
                out[i, side] = -10.0
    return out


# ------------------------------------------------------------------ where the last shot went
def turning_points(fl, start, stop):
    """Where the ball comes down in the picture and goes up again, on a smooth path on both sides: off the ground, the fence
    or a racket. -> [(frame, (x, y))], between two frames or in a short gap if need be."""
    n, out = P["turn_frames"], []
    for i in range(*np.searchsorted(fl.f, [start, stop + 1])):
        if i + 1 >= len(fl.f) or fl.f[i + 1] - fl.f[i] > P["turn_gap"]:
            continue
        b, c = fl.f[i], fl.f[i + 1]
        sides = []
        for lo, hi in ((np.searchsorted(fl.f, b - n), i + 1), (i + 1, np.searchsorted(fl.f, c + n, "right"))):
            t, xy = fl.when[lo:hi] - b, fl.px[lo:hi]
            if hi - lo < P["turn_side"] or xy[:, 1].max() > fl.px[len(sides) + i, 1]:
                break
            fit = np.polyfit(t, xy, 1 if hi - lo < 5 else 2)
            if np.abs(np.stack([np.polyval(fit[:, k], t) for k in (0, 1)], 1) - xy).mean() > P["turn_px"]:
                break
            sides.append((fit, xy[-1, 1] - xy[0, 1]))
        if len(sides) < 2 or sides[0][1] < P["turn_rise"] or -sides[1][1] < P["turn_rise"]:
            continue
        t = np.linspace(fl.when[i] - b - 0.5, fl.when[i + 1] - b + 0.5, 41)
        down, up = (np.stack([np.polyval(fit[:, k], t) for k in (0, 1)], 1) for fit, _ in sides)
        k = int(np.argmin(np.abs(down[:, 1] - up[:, 1])))
        low = (down[k] + up[k]) / 2
        out.append((int(round(b + t[k])), np.array([low[0], max(low[1], fl.px[i, 1], fl.px[i + 1, 1])])))
    return out


def on_the_way_to(fl, land, frame, stop):
    """Do the balls seen after a hit in `frame` lie on one flight that comes down at `land` (court cm) in frame `stop`?
    Those right after the hit as well: another ball may come down there."""
    i = np.arange(*np.searchsorted(fl.f, [frame + 1, stop + 1]))
    if len(i) < P["turn_min"]:
        return False
    t = (fl.when[i] - stop) / fl.fps
    near = np.ones(len(i))
    v, spin = np.zeros(3), 0.0
    for scale in (400.0, 150.0, 60.0, P["turn_off"], P["turn_off"], P["turn_off"]):
        middle = v - np.array([0, 0, -G]) * (stop - frame) / fl.fps / 2
        acc = np.array([0, 0, -G]) - K_DRAG * np.linalg.norm(middle) * middle * bool(v.any())
        depth = np.maximum((land + v * t[:, None] + 0.5 * acc * t[:, None] ** 2) @ fl.d_row + fl.d_off, 250.0)
        w = (np.sqrt(near) * fl.cam.f / depth / P["turn_off"])[:, None]
        A = np.concatenate([fl.n[i] * t[:, None, None], (fl.n[i][..., 2] * 0.5 * t[:, None] ** 2)[..., None]], -1) * w[..., None]
        b = (fl.rhs[i] - np.einsum("ijk,ik->ij", fl.n[i], land + 0.5 * acc * t[:, None] ** 2)) * w
        A, b = A.reshape(-1, 4), b.ravel()
        x = np.linalg.solve(A.T @ A + np.diag([1e-8, 1e-8, 1e-8, 1 / 300.0 ** 2]), A.T @ b)
        v, spin = x[:3], x[3]
        path = land + v * t[:, None] + 0.5 * (acc + [0, 0, spin]) * t[:, None] ** 2
        off = np.linalg.norm(fl.cam.project(path)[0] - fl.px[i], axis=1)
        near = 1 / (1 + (off / scale) ** 2) ** 2
    on = off < P["turn_off"]
    first = on[fl.f[i] <= frame + P["turn_start"] * fl.fps]
    return on.sum() >= max(P["turn_min"], P["turn_seen"] * len(i)) and (not len(first) or first.mean() >= 0.5)


def seen_landing(fl, frame, side, next_frame, expected=None):
    """The first bounce that can be seen after a rally's last hit. The ground under the turning point is the landing spot.
    Off the fence or a player instead, the spot is too far from the camera: at the far end still out, but at the near end a long
    ball can look in (all 5 of 5 such calls were right on the tuning matches, so there is no rule for it).
    Returns (frame, x, y, sigma) or None. expected: frame the flight before it should land."""
    fps, ahead = fl.fps, 1 if side == "near" else -1
    stop = min(frame + int(P["land_s"] * fps), next_frame - 5)
    if expected is not None:
        stop = min(stop, expected + int(P["land_late"] * fps))       # later would be its second bounce
    for b, low in turning_points(fl, frame + int(P["turn_from"] * fps), stop):
        x, y = fl.cam.ground(low[None], R_BALL)[0]
        if not np.isfinite(x):                       # above the horizon: over the fence
            return None
        if not on_the_way_to(fl, np.array([x, y, R_BALL]), frame, b):
            continue                                 # another ball
        if (x - NET_X) * ahead < P["land_net"]:
            return None                              # dropped at the net, or never got there
        rng = np.hypot(x - fl.cam.pos[0], y - fl.cam.pos[1])
        return b, x, y, np.array([rng ** 2 / (fl.cam.f * fl.cam.pos[2]) * 5.0 + 10, rng / fl.cam.f * 5.0 + 10])
    return None


def last_shot(fl, frame, side, next_frame):
    """Follow the ball after a rally's last hit: does it die in the net, or where does it come down?
    Returns (event_type, frame, x, y, sigma_xy) or None."""
    stop = min(frame + int(2.2 * fl.fps), next_frame - 10)
    a, z = np.searchsorted(fl.f, [frame + 6, stop + 1])
    if z - a < 3:
        return None
    ends = fl.f[a + 2:z]
    ta = np.full(len(ends), HN if side == "near" else HF)
    fa = np.full(len(ends), frame)
    s = fl.solve(fa, ends, ta, np.full(len(ends), EN))
    fg = s["frame_gain"].sum(1) - P["miss"] * np.maximum(ends - frame - (s["frame_gain"] > 0).sum(1), 0)
    k = int(np.argmax(fg))
    if (s["frame_gain"][k] > 0.2).sum() < 5:
        return None
    th, acc, cov = s["theta"][k], s["acc"][k], np.linalg.inv(s["N"][k])
    T = (ends[k] - frame) / fl.fps
    t = np.linspace(0, 3.0, 601)
    pos = th[:3] + th[3:6] * t[:, None] + 0.5 * acc * t[:, None] ** 2
    fwd = 1 if side == "near" else -1
    if th[3] * fwd < 200 or (pos[0, 0] - NET_X) * fwd > 300:
        return None
    ground = np.nonzero(pos[:, 2] < R_BALL)[0]
    ig = ground[0] if len(ground) else len(t) - 1
    cross = np.nonzero((pos[:ig + 1, 0] - NET_X) * fwd > 0)[0]
    if len(cross):
        c = cross[0]
        if pos[c, 2] < court_camera.net_height(pos[c, 1]) - 12:
            return "net", int(frame + round(t[c] * fl.fps)), NET_X, np.nan, np.array([np.nan, np.nan])
    elif not len(ground) or pos[ig, 0] * fwd < NET_X * fwd - 50:
        # never got to the net and the flight seen stops short of it: the net stopped it
        near_net = abs(th[0] + th[3] * T + 0.5 * acc[0] * T * T - NET_X) < 350
        if near_net or len(ground):
            return "net", int(ends[k]), NET_X, np.nan, np.array([np.nan, np.nan])
    if not len(ground):
        return None
    tg = t[ig]
    J = np.zeros((2, 7))
    J[0, 0] = J[1, 1] = 1
    J[0, 3] = J[1, 4] = tg
    extra = max(tg - T, 0)
    unsure_in = extra > P["seen_to_ground"]
    sg = np.sqrt(np.maximum(np.diag(J @ cov @ J.T), 0) + 25.0 ** 2 + (150.0 * extra) ** 2)
    if unsure_in and _in_bounds(pos[ig, :2], sg, fl.alley) is True:
        sg = np.full(2, np.nan)             # nobody saw it land in, so it does not count as in
    return "bounce", int(frame + round(tg * fl.fps)), pos[ig, 0], pos[ig, 1], sg


# ------------------------------------------------------------------ output
def _bounce_spot(seg_in, seg_out, fl, frame):
    """Landing spot (cm) and its sigma: the two flight fits and, if seen, the ground under the ball pixel."""
    est, var = [], []
    if seg_in is not None:
        est.append(seg_in["p1"][:2])
        var.append(seg_in["se"] ** 2 + 25.0 ** 2)
    if seg_out is not None and seg_out["ta"] in (BN, BF) and not seg_out.get("hidden"):
        est.append(seg_out["p0"][:2])
        var.append(seg_out["s0"] ** 2 + 30.0 ** 2)
    a, z = np.searchsorted(fl.f, [frame - 1, frame + 2])
    if z > a:
        i = a + int(np.argmax(fl.px[a:z, 1]))            # lowest of the neighbouring boxes
        g = fl.cam.ground(fl.px[i:i + 1], R_BALL)[0]
        if np.isfinite(g[0]):
            h = fl.cam.pos[2]
            rng = np.hypot(g[0] - fl.cam.pos[0], g[1] - fl.cam.pos[1])
            sx = rng ** 2 / (fl.cam.f * h) * 5.0 + 10
            est.append(g)
            var.append(np.array([sx ** 2, (rng / fl.cam.f * 5.0 + 10) ** 2]))
    est, var = np.array(est), np.array(var)
    w = 1 / var
    mean = (est * w).sum(0) / w.sum(0)
    spread = ((est - mean) ** 2 * w).sum(0) / w.sum(0)
    return mean, np.sqrt(1 / w.sum(0) + spread)


def _in_bounds(xy, sig, alley=0.0):
    """In or out by the landing spot (3 cm of grace for the line); nan when the spot is not known."""
    if np.isnan(sig).any():
        return np.nan
    return bool(-3.0 < xy[0] < COURT_L + 3.0 and -3.0 - alley < xy[1] < COURT_W + alley + 3.0)


COLS = ["rally_id", "rally_start_frame", "rally_end_frame", "has_hit", "event_type", "frame", "player_side",
        "table_x", "table_y", "pos_source", "pos_offset_frames", "in_bounds", "estimated", "shot_type",
        "shot_type_geometry_bounce_disagreement", "sigma_x", "sigma_y", "ball_seen"]


def _lost_landing(fl, seg, next_frame):
    """Row for the bounce of a shot that was lost in the middle of a rally, when it came down before the next hit."""
    frame, typ = (seg["fb"], seg["tb"]) if seg["tb"] in (HN, HF) else (seg["fa"], seg["ta"])
    if typ not in (SN, SF, HN, HF):
        return []
    r = last_shot(fl, frame, "near" if typ in (SN, HN) else "far", next_frame + 10)
    if r is None or r[0] != "bounce" or r[1] >= next_frame:
        return []
    _, at, x, y, sg = r
    inside = _in_bounds(np.array([x, y]), sg, fl.alley)
    return [dict(frame=at, event_type="bounce", player_side="", table_x=x, table_y=y, estimated=True, pos_source="fitted",
                 pos_offset_frames=0.0, shot_type="", sigma_x=sg[0], sigma_y=sg[1],
                 in_bounds=True if inside is True else np.nan)]                  # play went on, so nobody called it out


def _until_clearly_out(ev, alley=0.0):
    """A return or a later shot that lands far outside the court ends the rally: after that the ball is just knocked back."""
    hits = 0
    for i, e in enumerate(ev):
        hits += e["event_type"] == "hit"
        if hits > 1 and e["event_type"] == "bounce" and e["pos_source"] == "measured":
            x, y = e["table_x"], e["table_y"]
            if max(-x, x - COURT_L) > max(P["clearly_out"], 2 * e["sigma_x"]) or \
                    max(-y, y - COURT_W) - alley > max(P["clearly_out"], 2 * e["sigma_y"]):
                return ev[:i + 1]
    return ev


def _bounced_before_serving(ev):
    """Nothing but a ball that leaves the server's hand and comes down far short of the net: no serve does that."""
    if [e["event_type"] for e in ev] != ["hit", "bounce"]:
        return False
    x = ev[1]["table_x"]
    return (NET_X - x if ev[0]["player_side"] == "near" else x - NET_X) > P["short_serve"]


def to_rows(rallies, fl):
    rows, rid = [], 0
    for upcoming, segs in enumerate(rallies, 1):
        ev = []
        nodes, lost = [(segs[0]["fa"], segs[0]["ta"], None, segs[0])], []
        for k, s in enumerate(segs):
            if k and s["fa"] != segs[k - 1]["fb"]:                       # play went on after a lost shot
                nodes.append((s["fa"], s["ta"], None, s))
                lost += _lost_landing(fl, segs[k - 1], s["fa"])
            follows = k + 1 < len(segs) and segs[k + 1]["fa"] == s["fb"]
            nodes.append((s["fb"], s["tb"], s, segs[k + 1] if follows else None))
        for frame, typ, sin, sout in nodes:
            if typ == EN or typ in DEAD:
                continue
            seen = bool(((fl.f >= frame - 2) & (fl.f <= frame + 2)).any())
            row = dict(frame=int(frame), estimated=not seen, pos_source="measured" if seen else "fitted",
                       pos_offset_frames=0.0, in_bounds=np.nan, player_side="", shot_type="")
            if typ in (SN, SF, HN, HF):
                side = "near" if typ in (SN, HN) else "far"
                xy = (sout["p0"] if sout is not None else sin["p1"])[:2]
                row.update(event_type="hit", player_side=side, table_x=xy[0], table_y=xy[1],
                           shot_type="serve" if typ in (SN, SF) else "")
            elif typ in (BN, BF):
                xy, sg = _bounce_spot(sin, sout, fl, frame)
                row.update(event_type="bounce", table_x=xy[0], table_y=xy[1], sigma_x=sg[0], sigma_y=sg[1],
                           in_bounds=_in_bounds(xy, sg, fl.alley), estimated=False, pos_source="measured")
            else:
                row.update(event_type="net", table_x=NET_X, table_y=np.nan)
            ev.append(row)
        ev = _until_clearly_out(sorted(ev + lost, key=lambda e: e["frame"]), fl.alley)
        nxt = rallies[upcoming][0]["fa"] if upcoming < len(rallies) else int(fl.f[-1]) + 100
        if len(ev) > 1 and ev[-1]["event_type"] == "net" and ev[-2]["event_type"] == "hit":
            if seen_landing(fl, ev[-2]["frame"], ev[-2]["player_side"], nxt):
                ev.pop()                                     # it came down on the other side, so no net
        if ev and ev[-1]["event_type"] == "hit":
            r = last_shot(fl, ev[-1]["frame"], ev[-1]["player_side"], nxt)
            if r and r[0] == "net" and seen_at_net(fl.at_net, r[1], fl.fps) < P["at_net"]:
                r = None                                     # nobody saw where that shot ended
            land = seen_landing(fl, ev[-1]["frame"], ev[-1]["player_side"], nxt, r[1] if r and r[0] == "bounce" else None)
            if land:
                fr, x, y, sg = land
                ev.append(dict(frame=fr, event_type="bounce", player_side="", table_x=x, table_y=y,
                               estimated=False, pos_source="measured", pos_offset_frames=0.0, shot_type="",
                               sigma_x=sg[0], sigma_y=sg[1], in_bounds=_in_bounds(np.array([x, y]), sg, fl.alley)))
            elif r is not None:
                kind, fr, x, y, sg = r
                ev.append(dict(frame=fr, event_type=kind, player_side="", table_x=x, table_y=y, estimated=True,
                               pos_source="fitted", pos_offset_frames=0.0, shot_type="", sigma_x=sg[0], sigma_y=sg[1],
                               in_bounds=_in_bounds(np.array([x, y]), sg, fl.alley) if kind == "bounce" else np.nan))
        if len(ev) > 1 and ev[-1]["event_type"] == "bounce" and ev[-2]["event_type"] == "hit" and \
                stayed_on_own_side(fl, ev[-2]["player_side"], ev[-1]["frame"], ev[-1]["table_x"], ev[-1]["table_y"]):
            ev[-1].update(event_type="net", table_x=NET_X, table_y=np.nan, sigma_x=np.nan, sigma_y=np.nan, in_bounds=np.nan)
        if _bounced_before_serving(ev):
            continue
        rid += 1
        hits = [e["frame"] for e in ev if e["event_type"] == "hit"]
        after = fl.f[fl.linked] - (hits[-1] if hits else 0)
        seen = ((after > 0) & (after <= 1.5 * fl.fps)).sum() / (1.5 * fl.fps) if hits else np.nan   # share of frames
        for row in ev:
            row.update(ball_seen=seen, rally_id=rid, rally_start_frame=ev[0]["frame"], rally_end_frame=ev[-1]["frame"], has_hit=True)
        rows += ev
    return pd.DataFrame(rows, columns=COLS)


def chunks(f, gap):
    cut = np.nonzero(np.diff(f) > gap)[0] + 1
    return np.split(np.arange(len(f)), cut)


STRETCHES = []     # in a worker: every stretch of play, so a task only has to name one


def _start_worker(stretches, settings):
    STRETCHES[:] = stretches
    P.update(settings)


def _solve_task(task):
    k, s = task
    fl, times = STRETCHES[k]
    return solve_batch(fl, times, s)


def _decode_task(task):
    k, S, heard, play = task
    return decode_chunk(*STRETCHES[k], S, heard, play)


@contextlib.contextmanager
def _helpers(workers, stretches):
    """map(), shared out over this many processes"""
    if workers < 2:
        _start_worker(stretches, P)
        yield map
        return
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(stretches, dict(P))) as ex:
        yield ex.map


def _solve(share, stretches):
    """The solving is shared out in small batches: one long rally would otherwise keep a single core busy for minutes."""
    tasks = []
    for k, (fl, times) in enumerate(stretches):
        ia, ib = time_pairs(times, fl.fps)
        tasks += [(times[ib[s]] - times[ia[s]], k, s) for s in range(0, len(ia), BATCH)]
    tasks.sort(reverse=True)                                                 # longest flights take longest
    solved = {(k, s): out for (_, k, s), out in zip(tasks, share(_solve_task, [t[1:] for t in tasks]))}
    parts = [[solved[key] for key in sorted(solved) if key[0] == k] for k in range(len(stretches))]
    return [_joined(p) if p else None for p in parts]


def _decode(share, solved, heard=None, play=None):
    return [r for part in share(_decode_task, [(k, S, heard, play) for k, S in enumerate(solved)]) for r in part]


def _measure_ball_size(workers, stretches):
    """The size settings for this video: compression and movement blur make the ball look bigger, by how much differs a lot.
    A sample of the stretches is solved without looking at the size; the flights that end in a bounce give the distances.
    Too few of those: the size is not looked at."""
    sample, frames = [], 0
    for k in np.random.default_rng(0).permutation(len(stretches)):
        if frames < SIZE_SAMPLE:
            sample.append(stretches[k])
            frames += int(stretches[k][0].linked.sum())
    kept, unseen = dict(P), dict(size_sig=0.0, size_w=0.0)
    P.update(unseen)
    try:
        with _helpers(workers, sample) as share:
            seen = [x for part in share(_seen_sizes, enumerate(_solve(share, sample))) for x in part]
    finally:
        P.update(kept)
    if len(seen) < SIZE_MIN:
        return unseen
    true, looks = np.array(seen).T
    w = np.ones(len(true))
    for _ in range(20):                                              # a line through most of them
        a, b = np.linalg.lstsq(np.c_[true, np.ones(len(true))] * w[:, None], looks * w, rcond=None)[0]
        w = 1 / np.sqrt(1 + ((looks - a * true - b) / 2) ** 2)
    a = float(np.clip(a, 0.15, 1.1))
    return dict(size_a=a, size_b=float(np.median(looks - a * true)))


def _seen_sizes(task):
    """(size at its distance, size in the picture) of the balls on the flights that end in a bounce, one stretch"""
    k, S = task
    fl, times = STRETCHES[k]
    out = []
    for s in (s for rally in (decode_chunk(fl, times, S) if S is not None else []) for s in rally):
        if s["hidden"] or s["tb"] not in (BN, BF) or s["gain"] < 12:
            continue
        flight = fl.solve(*(np.array([s[q]]) for q in ("fa", "fb", "ta", "tb")))
        a, z = np.searchsorted(fl.f, [s["fa"], s["fb"] + 1])
        t = ((fl.when[a:z] - s["fa"]) / fl.fps)[:, None]
        pos = flight["theta"][0, :3] + flight["theta"][0, 3:6] * t + 0.5 * flight["acc"][0] * t ** 2
        size = fl.size[a:z, 0]
        ok = (flight["frame_gain"][0, :z - a] > 0.8) & np.isfinite(size)
        out += list(zip(2 * R_BALL * fl.cam.f / np.linalg.norm(pos - fl.cam.pos, axis=1)[ok], size[ok]))
    return out


def find_events(ball, players, cam, fps, candidates, setups=None, workers=1, team=None, sound=None, play=None):
    """ball: linked ball table (one box per frame); candidates: every detector box; setups: serve formations
    [(start frame, end frame, serving side)] from serve_formation. Pixels must be the camera's. team: doubles, from
    team_positions. sound: hit_sounds.Sound of the video. play: per frame what play_judge says."""
    singles = dict(P)
    P.update(DOUBLES if team is not None else {})
    try:
        return _find_events(ball, players, cam, fps, candidates, setups, workers, team, sound, play)
    finally:
        P.update(singles)


def _find_events(ball, players, cam, fps, candidates, setups, workers, team, sound, play):
    f, px = ball_arrays(ball)
    if len(f) < 8:
        return pd.DataFrame(columns=COLS)
    nframes = int(f.max()) + 200
    off = out_of_reach(players, cam, f, px, nframes)
    if team is None:
        pl, who = players_by_side(players, cam, nframes), dict(off=off)
    else:
        gone = out_of_sight(team, off, nframes)[..., None]
        pl = np.where(gone, np.nan, closest(team, nframes, f, px))
        who = dict(servers=_bridged(deepest(team, nframes)), alley=ALLEY, off=np.where(gone[..., 0], np.nan, off))
    boxes = candidate_boxes(candidates, f, px)
    parts = [c for c in chunks(f, int(1.8 * fps)) if len(c) >= 8]
    who["late"] = late = frame_timing.lateness([(f[c], px[c]) for c in parts], int(boxes[0].max()) + 1)
    stretches = []
    for c in parts:
        a, z = np.searchsorted(boxes[0], [f[c[0]] - 20, f[c[-1]] + 16])
        times = candidate_times(f[c], px[c], f[c] + late[f[c]])
        if len(times) > 1:
            stretches.append((Flights(cam, tuple(v[a:z] for v in boxes), fps, pl, setups, **who), times))
    whole = Flights(cam, boxes, fps, pl, at_net=frames_at_net(cam, candidates, alley=who.get("alley", 0.0)),
                    every=_every_box(candidates), **who)
    P.update(_measure_ball_size(workers, stretches))
    with _helpers(workers, stretches) as share:
        solved = _solve(share, stretches)
        rows = to_rows(_decode(share, solved, play=play), whole)
        heard = sound.evidence(rows, cam, (np.arange(len(late)) + late) / fps) if sound is not None else None
        return rows if heard is None else to_rows(_decode(share, solved, heard, play), whole)
