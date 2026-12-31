"""How likely each call of a point's winner is right, before the score is followed.

Some endings are seen well (a ball in the net) and some are half guessed (a slow ball that lands near a line after a second
out of sight). A forest of small decision trees, grown on tuning matches with a scoreboard by Training/fit_call_certainty.py,
turns 26 plain numbers about the ending into the share of such calls that were right. Six of them come from point_watcher,
which watched the end of the point without knowing the call; they are 0 where it could not.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import config

TREES = Path(__file__).with_name("call_certainty.npz")
OTHER = {"near": "far", "far": "near"}
UNKNOWN_SIGMA, LINE_SIGMA = 100.0, 20.0         # cm: a landing without its own uncertainty; what is added to every one
SIGNS = ["unsure", "no_return", "net", "doubles", "sure_in", "sure_out", "sigma_long", "sigma_wide", "ball_seen", "one_hit", "hits",
         "last_s", "slow", "fast", "gap", "lined_up", "server_hit", "near_baseline", "near_sideline", "hidden_s",
         "watched", "agree", "agree_1", "agree_2", "play_after", "hit_back"]
SEEN_BY_WATCHER = SIGNS[-6:]                    # all 0 when point_watcher could not watch


def _share_below(z):
    """Of a normal distribution, near enough: how much of it lies below z."""
    return 1 / (1 + np.exp(-1.702 * z))


def signs(events, out, fps):
    """One row of SIGNS per outcome row."""
    doubles = config.MATCH_TYPE == "doubles"
    alley = float(config.DOUBLES_ALLEY) if doubles else 0.0
    by_rally = {r: g.sort_values("frame") for r, g in events.groupby("rally_id")}
    rows = []
    for o in out.itertuples():
        e = by_rally[o.rally_id]
        hits, last = e[e.event_type == "hit"], e.iloc[-1]
        hit = hits.iloc[-1] if len(hits) else None
        bounce = last.event_type == "bounce" and np.isfinite(last.table_x) and np.isfinite(last.table_y)
        long = wide = 0.0
        sx = sy = UNKNOWN_SIGMA / 2
        inside = 0.5
        if bounce:
            long = min(last.table_x, config.TABLE_W - last.table_x)
            wide = min(last.table_y + alley, config.TABLE_H + alley - last.table_y)
            sx, sy = (float(getattr(last, k, np.nan)) for k in ("sigma_x", "sigma_y"))
            sx, sy = (s if np.isfinite(s) else UNKNOWN_SIGMA for s in (sx, sy))
            inside = _share_below(long / np.hypot(sx, LINE_SIGMA)) * _share_below(wide / np.hypot(sy, LINE_SIGMA))
        odds = abs(np.log((inside + 0.03) / (1.03 - inside)))
        last_s = (last.frame - hit.frame) / fps if hit is not None else 0.0
        far = abs(last.table_x - hit.table_x) / 100 if hit is not None else np.nan
        speed = far / max(last_s, 0.1) if np.isfinite(far) else 15.0                  # m/s along the court
        before = e.iloc[-3] if len(e) > 2 else None                                   # the bounce the last shot was hit after
        gap = (hit.frame - before.frame) / fps if hit is not None and before is not None and before.event_type == "bounce" else 0.0
        no_return, error, net = o.reason == "opponent_no_return", o.reason == "opponent_error", last.event_type == "net"
        seen = getattr(last, "ball_seen", np.nan)
        told = [float(getattr(last, k, np.nan)) for k in ("watched_1", "watched_2", "watched_play", "watched_return")]
        watched = bool(np.isfinite(told).all())
        one, two = (t if o.winner == "near" else -t for t in told[:2]) if watched else (0.0, 0.0)
        rows.append([o.unsure, no_return, net, doubles, odds * no_return, odds * (error and not net),
                     np.log(sx + 5) * bounce, np.log(sy + 5) * bounce, seen if np.isfinite(seen) else 0.0,
                     len(hits) <= 1, min(len(hits), 12), min(last_s, 3), max(15 - speed, 0), max(speed - 25, 0), min(gap, 3),
                     getattr(last, "formation", -1) >= 0, hit is not None and hit.player_side == o.server,
                     np.exp(-abs(long) / 50) * bounce, np.exp(-abs(wide) / 30) * bounce, max(last_s - 1.3, 0),
                     watched, (one + two) / 2, one, two, *(told[2:] if watched else (0.0, 0.0))])
    return pd.DataFrame(np.array(rows, float).reshape(-1, len(SIGNS)), index=out.index, columns=SIGNS)


@lru_cache(1)
def _forest():
    with np.load(TREES) as f:
        assert list(f["signs"]) == SIGNS, "call_certainty.npz was grown on other signs: run Training/fit_call_certainty.py"
        return tuple(f[k] for k in ("roots", "sign", "split", "left", "right", "share"))


def chance(values):
    """How likely each call is right (rows of SIGNS)."""
    roots, sign, split, left, right, share = _forest()
    x = np.asarray(values, float).astype(np.float32)          # as the trees were grown
    at = np.repeat(roots[None], len(x), axis=0)               # (calls, trees): the node each one has come to
    row = np.arange(len(x))[:, None]
    while (sign[at] >= 0).any():
        inner = sign[at] >= 0
        down = np.where(x[row, np.maximum(sign[at], 0)] <= split[at], left[at], right[at])
        at = np.where(inner, down, at)
    return share[at].mean(1)


def add(events, out, fps):
    """The outcome rows with a new column `certainty`: how likely the winner is right, nan where nobody won."""
    called = out.winner.isin(list(OTHER))
    values = np.full(len(out), np.nan)
    if called.any():
        values[called.to_numpy()] = chance(signs(events, out[called], fps))
    return out.assign(certainty=values.round(3))
