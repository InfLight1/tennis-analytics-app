"""Is a point being played right now, and is somebody hitting the ball? Judged from how the players look, not from the ball.

The ball is often out of sight just when a point ends, and people knock it about between points. Players give it away: they
run, split-step and swing in a point, and turn and walk after it. player_looks gives 128 numbers per player, eight times a
second. Two small networks (play_judge.npz, made by Training/train_play_judge.py on matches with a scoreboard) read them: one
sees everybody on court for a second before and after, the other one player for three eighths of a second. ball_flight adds
what they say (log odds) to its choice of hits, bounces and ends of points.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import ball_flight

WEIGHTS = Path(__file__).with_name("play_judge.npz")
PER_SECOND, NUMBERS, HEADS = 8, 128, 4
PLAY_AROUND, HIT_AROUND = np.arange(-8, 9, 2) / PER_SECOND, np.arange(-3, 4) / PER_SECOND        # s: the moments looked at
BALL_WITHIN_S, BALL_BOXES, BALL_CONFIDENCE = 3.0, 6, 0.25        # nobody plays where no ball is seen for this long
HOLD_S = 0.3                     # what was judged holds this long where a moment is missing
SLOTS = 4                        # near left, near right, far left, far right; singles: the first and the third
MIDDLE = 411.0                   # cm, the middle of the court


def is_moment(frame, fps):
    """The frames looked at: the nearest ones to every eighth of a second."""
    return round(round(frame * PER_SECOND / fps) * fps / PER_SECOND) == frame


@lru_cache(1)
def _weights():
    with np.load(WEIGHTS) as f:
        return {k: f[k].astype(np.float32) for k in f.files}


def squeeze(numbers):
    """(pictures, 768) from the picture model -> (pictures, 128)"""
    w = _weights()
    return (numbers - w["mean"]) / w["sd"] @ w["basis"]


# ------------------------------------------------------------------ who stands where
def _slots(at, doubles):
    """at: the players over our court at one moment -> the index of the one in each slot, -1 for nobody"""
    out = [-1] * SLOTS
    x, y = at.x.to_numpy(), at.y.to_numpy()
    for first, side in ((0, x <= ball_flight.NET_X), (2, x > ball_flight.NET_X)):
        w = np.flatnonzero(side)
        if not len(w):
            continue
        if not doubles:
            tall, wide = (at.y2 - at.y1).to_numpy(), (at.x2 - at.x1).to_numpy()
            off = np.abs(y - MIDDLE) + 0.5 * np.abs(x - 2450) if first else -tall * wide
            out[first] = w[off[w].argmin()]
            continue
        off = np.abs(y - MIDDLE) + 0.3 * np.clip(np.abs(x - ball_flight.NET_X) - 1300, 0, None)
        w = w[np.argsort(off[w], kind="stable")][:2]
        w = w[np.argsort(y[w])]
        if len(w) == 2:
            out[first:first + 2] = w
        else:
            out[first + (y[w[0]] >= MIDDLE)] = w[0]
    return out


def inputs(looks, players, cam, fps, balls, doubles):
    """(moments: frame numbers, (moments, slots, numbers) what the networks read, (moments, slots) who is there, and where in cm).
    players and balls: boxes in the camera's pixels."""
    seen = pd.DataFrame(dict(frame=looks["frame"], track_id=looks["track_id"], row=np.arange(len(looks["frame"]))))
    at = ball_flight.team_positions(players, cam).merge(seen, on=["frame", "track_id"]).sort_values("frame", kind="stable")
    ball = np.sort(balls.frame[balls.confidence > BALL_CONFIDENCE].to_numpy())
    frames = np.unique(at.frame.to_numpy(int))
    near = np.searchsorted(ball, frames + BALL_WITHIN_S * fps) - np.searchsorted(ball, frames - BALL_WITHIN_S * fps)
    frames = frames[near >= BALL_BOXES]
    row = np.full((len(frames), SLOTS), -1)
    place = np.full((len(frames), SLOTS, 3), np.nan)
    half = cam.size[0] / 1920                                                  # it learned from 1080p
    for i, (_, g) in enumerate(at[at.frame.isin(frames)].groupby("frame", sort=True)):
        for j, k in enumerate(_slots(g, doubles)):
            if k >= 0:
                p = g.iloc[k]
                row[i, j], place[i, j] = p.row, (p.x, p.y, (p.y2 - p.y1) / half)
    return frames, *numbers(np.where(row[..., None] >= 0, looks["looks"][row], 0), place, frames / fps, doubles), place[..., :2]


def numbers(looks, place, seconds, doubles):
    """looks: (moments, slots, 128); place: (moments, slots, 3): x and y in cm and the box height in 1080p pixels, nan for nobody"""
    there = np.isfinite(place[..., 0])
    toward = np.where(np.arange(SLOTS) < 2, place[..., 0], ball_flight.COURT_L - place[..., 0])     # both ends look alike
    where = np.stack([toward / 1000, (place[..., 1] - MIDDLE) / 500, np.log(place[..., 2] / 150)], -1)
    pace = np.zeros_like(where)
    passed = np.diff(seconds)[:, None, None]
    pace[1:] = np.where(passed < 0.3, (where[1:] - where[:-1]) / np.maximum(passed, 0.05), 0)
    known = np.isfinite(pace).all(-1)[..., None]
    x = np.concatenate([looks, np.nan_to_num(where), np.clip(np.nan_to_num(pace), -3, 3) / 2, known,
                        np.full(known.shape, doubles)], -1).astype(np.float32)
    return x, there


# ------------------------------------------------------------------ the networks
def around(seconds, offsets):
    """(moments, offsets) which moment lies there, -1 for none"""
    out = np.full((len(seconds), len(offsets)), -1)
    for k, o in enumerate(offsets):
        j = np.clip(np.searchsorted(seconds, seconds + o - 0.5 / PER_SECOND), 0, len(seconds) - 1)
        out[:, k] = np.where(np.abs(seconds[j] - seconds - o) < 0.09, j, -1)
    return out


def _norm(x, w, name):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-5) * w[f"{name}.weight"] + w[f"{name}.bias"]


def _linear(x, w, name):
    return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]


def network(w, x, there, slot):
    """A small transformer. x: (n, players, moments, numbers); there: (n, players, moments); slot: (n or 1, players) -> n log odds"""
    n = len(x)
    x = _linear(x, w, "i") + w["p.weight"][slot][:, :, None] + w["t.weight"]
    x = np.concatenate([np.broadcast_to(w["c"], (n, 1, x.shape[-1])), x.reshape(n, -1, x.shape[-1])], 1)
    hide = np.where(np.c_[np.ones(n, bool), there.reshape(n, -1)], 0, -1e9)[:, None, None].astype(np.float32)
    for layer in ("e.layers.0", "e.layers.1"):
        q, k, v = np.split(x_ := _norm(x, w, f"{layer}.norm1") @ w[f"{layer}.self_attn.in_proj_weight"].T
                           + w[f"{layer}.self_attn.in_proj_bias"], 3, -1)
        q, k, v = (a.reshape(n, x_.shape[1], HEADS, -1).transpose(0, 2, 1, 3) for a in (q, k, v))
        look = q @ k.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1]).astype(np.float32) + hide
        look = np.exp(look - look.max(-1, keepdims=True))
        look = (look / look.sum(-1, keepdims=True) @ v).transpose(0, 2, 1, 3).reshape(x.shape)
        x = x + _linear(look, w, f"{layer}.self_attn.out_proj")
        x = x + _linear(np.maximum(_linear(_norm(x, w, f"{layer}.norm2"), w, f"{layer}.linear1"), 0), w, f"{layer}.linear2")
    return _linear(_norm(x[:, 0], w, "o.0"), w, "o.1")[:, 0]


def _asked(kind, count, x, there, slot):
    """The mean of the networks of one kind, a part at a time. x, there, slot: functions of the part."""
    w = _weights()
    nets = [{k[len(m):]: v for k, v in w.items() if k.startswith(m)} for m in sorted({k.split("/")[0] + "/" for k in w if k.startswith(kind)})]
    parts = [slice(a, a + 2048) for a in range(0, count, 2048)]
    ask = lambda p: np.mean([network(net, x(p), there(p), slot(p)) for net in nets], 0)
    with ThreadPoolExecutor() as side_by_side:
        return np.concatenate(list(side_by_side.map(ask, parts)))


def judge(x, there, seconds):
    """((moments,) a point is being played, (moments, slots) this player is hitting) in log odds, nan for nobody"""
    w = around(seconds, PLAY_AROUND)
    seen = (there[w] & (w >= 0)[..., None]).transpose(0, 2, 1)
    playing = _asked("play", len(x), lambda p: x[w[p]].transpose(0, 2, 1, 3), lambda p: seen[p], lambda p: np.arange(SLOTS)[None])
    at, who = np.nonzero(there)
    w = around(seconds, HIT_AROUND)[at]
    seen = (there[w, who[:, None]] & (w >= 0))[:, None]
    hitting = np.full(there.shape, np.nan)
    hitting[at, who] = _asked("hit", len(at), lambda p: x[w[p], who[p][:, None]][:, None], lambda p: seen[p], lambda p: who[p][:, None])
    return playing, hitting


def per_frame(moments, playing, hitting, fps, frames):
    """(frames, 3) log odds that a point is on, that somebody at the near end hits, at the far end; 0 where nothing is known"""
    out = np.zeros((frames, 3))
    if len(moments) < 2:
        return out
    now = np.arange(frames)
    j = np.clip(np.searchsorted(moments, now), 1, len(moments) - 1)
    held = np.minimum(np.abs(moments[j] - now), np.abs(moments[j - 1] - now)) <= HOLD_S * fps
    ends = [np.where(np.isfinite(h).any(1), np.nan_to_num(h, nan=-9.0).max(1), 0.0) for h in (hitting[:, :2], hitting[:, 2:])]
    for k, y in enumerate((playing, *ends)):
        out[:, k] = np.where(held, np.interp(now, moments, y), 0.0)
    return out


def evidence(looks, players, cam, fps, balls, doubles, frames):
    """looks: from player_looks. -> per_frame, or None without any"""
    if looks is None or not len(looks["frame"]):
        return None
    moments, x, there, _ = inputs(looks, players, cam, fps, balls, doubles)
    if not len(moments):
        return None
    return per_frame(moments, *judge(x, there, moments / fps), fps, frames)
