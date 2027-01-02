"""Which player (or doubles team) is at which end, rally by rally, by what they look like.

player_looks describes every player eight times a second. When the players change ends, two looks trade places: what the near end
gains is what the far end loses. So this follows the difference between both ends through the match. Light and shade change it
slowly and are taken out; a change of ends turns it around at once and comes after a rest. Six slightly different readings
vote, as each of them alone is now and then misled. If the looks don't trade places clearly, the shirts and shorts are asked
(player_appearance, which says nothing in every fourth match), then the score.
On the 47 tuning recordings: 2,678 of 2,694 points at the right end.
"""
import numpy as np

import play_judge

NUMBERS = play_judge.NUMBERS
BEFORE_S, AFTER_S = 0.7, 1.5                   # around a rally, the players are looked at from and until then
LEAST = 4                                      # pictures of an end in a rally, else it was not seen
MIN_RALLIES = 8
REST_S, CHANGE = (15.0, 45.0, 60.0), (0.004, 0.035, 0.18, 0.45)      # how often the ends change, by the rest before (score_reader.REST)
USUAL_REST = 40.0                              # s, where it is not known
NO_RESTS = 10.0                                # s: with a shorter usual rest, somebody cut the rests out of the video
VOTES = ((4, 2.0), (4, 3.0), (6, 2.0), (6, 3.0), (9, 2.0), (9, 3.0))  # (how many directions of the difference are followed, caution)
LEAD = 4.0                                     # a single rally says at most this much (log odds)
ROUNDS = 40
NO_TRADE, CLEAR_TRADE = 0.20, 0.40             # how much the ends trade looks: nobody changed ends 0.09 (in 1 of 20: 0.30), changes 0.48


def chances(looks, players, cam, fps, balls, doubles, events):
    """{rally_id: how likely the players have swapped ends since the first rally}, or None when the looks cannot tell.
    The same inputs as play_judge.evidence; events: rows with rally_id and frame."""
    if looks is None or not len(looks["frame"]):
        return None
    moments, x, there, _ = play_judge.inputs(looks, players, cam, fps, balls, doubles)
    spans = events.groupby("rally_id").frame.agg(["min", "max"]).sort_values("min")
    if len(spans) < MIN_RALLIES:
        return None
    near, far = np.full((2, len(spans), NUMBERS), np.nan)
    for i, (start, end) in enumerate(spans.to_numpy()):
        now = slice(*np.searchsorted(moments, [start - BEFORE_S * fps, end + AFTER_S * fps]))
        for out, slots in ((near, slice(0, 2)), (far, slice(2, 4))):
            seen = x[now, slots, :NUMBERS][there[now, slots]]
            if len(seen) >= LEAST:
                out[i] = seen.mean(0, dtype=float)
    rest = np.r_[np.nan, (spans["min"].to_numpy()[1:] - spans["max"].to_numpy()[:-1]) / fps]
    found = trade_places(near, far, rest)
    if found is None:
        return None
    chance, trade = found
    print(f"[ends] looks trade places by {trade:.2f}, {(np.diff(chance > 0.5) != 0).sum()} changes of ends")
    if trade <= NO_TRADE:
        return None
    return dict(zip(spans.index.astype(int), 0.5 + (chance - 0.5) * min((trade - NO_TRADE) / (CLEAR_TRADE - NO_TRADE), 1)))


def trade_places(near, far, rest):
    """near, far: (rallies, numbers) the looks at both ends, nan where nobody was seen; rest: seconds before each rally.
    -> (chance that the ends are swapped in each rally, the first one being as it is; how clearly the looks trade places)"""
    ok = ~(np.isnan(near) | np.isnan(far)).any(1)
    if ok.sum() < MIN_RALLIES:
        return None
    near, far = (np.where(ok[:, None], x, 0) - np.median(x[ok], 0) for x in (near, far))
    if np.nanmedian(rest) < NO_RESTS:
        rest = np.full(len(rest), np.nan)
    change = np.array(CHANGE)[np.searchsorted(REST_S, np.nan_to_num(rest, nan=USUAL_REST))]
    votes = [_follow(near, far, ok, change, *how) for how in VOTES]
    votes = [v for v in votes if v is not None]
    if not votes:
        return None
    sides, trades = np.array([2 * z - 1 for z, _ in votes]), np.array([t for _, t in votes])
    weight = np.maximum(trades, 0.02)
    agree = sides @ sides.T
    sides *= np.sign(agree[(np.abs(agree) @ weight).argmax()] + 1e-9)[:, None]
    side = weight @ sides / weight.sum()
    first = side[ok][0]
    return (1 + side * (-1 if first > 0 else 1)) / 2, float(np.median(trades))


def _steady_units(difference):
    """A matrix that gives the difference in units of how much it changes from one rally to the next, when the ends mostly stay"""
    step = np.diff(difference, axis=0) / 2 ** 0.5
    size = np.linalg.norm(step, axis=1)
    step = step[size <= np.quantile(size, 0.85)]
    spread = step.T @ step / len(step)
    spread = 0.7 * spread + 0.3 * np.diag(np.diag(spread)) + 1e-4 * np.eye(len(spread))
    return np.linalg.cholesky(np.linalg.inv(spread))


def _follow(near, far, ok, change, directions, caution):
    """One reading -> (chance of one of the two line-ups in each rally, how much the looks trade places), or None"""
    time = np.linspace(-1, 1, len(ok))
    drift = np.stack([np.ones(len(ok)), time], 1)
    y = (near - far)[ok]
    y = y @ _steady_units(y)
    rest = y - drift[ok] @ np.linalg.lstsq(drift[ok], y, rcond=None)[0]
    most = np.quantile(np.abs(rest), 0.995)
    main = np.linalg.svd(np.clip(rest, -most, most), full_matrices=False)[2][:directions]
    followed = np.zeros((len(ok), len(main)))
    followed[ok] = np.clip(y - y.mean(0), -3 * most, 3 * most) @ main.T
    rest = np.where(ok[:, None], followed - drift @ np.linalg.lstsq(drift[ok], followed[ok], rcond=None)[0], 0)
    starts = [*np.linalg.svd(rest, full_matrices=False)[0].T[:4], *rest.T[:3]]
    usual = np.median(np.abs(np.concatenate([np.diff(x[ok], axis=0) for x in (near, far)])), 0) + 1e-3
    empty, best = _sequence(np.zeros(len(ok)), change)[0], None
    for start in starts:
        for share in (0.35, 0.5, 0.65):
            found = _two_line_ups(followed, ok, drift, change, caution, np.where(start > np.quantile(start, share), 0.95, 0.05))
            if found is None:
                continue
            fit, z = found
            a, b = (_turn(x, ok, drift, z) / usual for x in (near, far))
            trade = -float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
            good = (fit - empty) * max(trade, 0.02)
            if best is None or good > best[0]:
                best = good, z, trade
    return best and best[1:]


def _two_line_ups(y, ok, drift, change, caution, z):
    """Refine z, the chance of one of the two line-ups -> (how well it fits, z)"""
    for _ in range(ROUNDS):
        on = z * ok
        if min(on.sum(), ok.sum() - on.sum()) < 2:
            return None
        known = np.c_[drift, z - 0.5]
        both = (known * ok[:, None]).T @ known + 1e-2 * np.eye(3)
        both[-1, -1] += (z * (1 - z) * ok).sum()
        *slow, turn = np.linalg.solve(both, (known * ok[:, None]).T @ y)
        middle = drift @ np.array(slow)
        off = [((y - middle - side * turn) ** 2).sum(1) for side in (0.5, -0.5)]
        spread = max(np.median(np.minimum(*off)[ok]) / y.shape[1], 1.0)
        fit, z = _sequence(np.where(ok, np.clip((off[1] - off[0]) / 2 / spread / caution, -LEAD, LEAD), 0), change)
    return fit, z


def _turn(x, ok, drift, z):
    """What a change of ends does to the looks at one end"""
    known = np.c_[drift, z - 0.5][ok]
    return np.linalg.solve(known.T @ known + 1e-2 * np.eye(3), known.T @ x[ok])[-1]


def _sequence(lead, change):
    """Forward and backward over the rallies. lead: log odds of the one line-up; change: how often it changes before each rally"""
    step = np.stack([np.stack([1 - change, change], 1), np.stack([change, 1 - change], 1)], 1)
    fits = np.exp(np.c_[-lead, lead] / 2)
    ahead, total, now = np.zeros((len(lead), 2)), 0.0, np.array([0.5, 0.5])
    for i, fit in enumerate(fits):
        now = (now @ step[i] if i else now) * fit
        total += np.log(now.sum())
        now = ahead[i] = now / now.sum()
    back, z = np.ones(2), np.zeros(len(lead))
    for i in range(len(lead) - 1, -1, -1):
        both = ahead[i] * back
        z[i] = both[1] / both.sum()
        back = step[i] @ (fits[i] * back)
        back /= back.sum()
    return total, z
