"""
Which player (or doubles team) is at which end, rally by rally.

A wrong end hands every point of a game to the other player, so this matters more than any single point. player_ends tells it
better, from the picture model's numbers; the colours are asked when that step is missing or unsure.

In every rally the colours of shirt and shorts are read at both ends, only from people on this court. When the players change
ends, two outfits trade places: both ends change colour, and the change at one end is the opposite of the change at the
other. Light and shade don't do that. So two sets of outfits are learnt from the whole match, and a change of ends counts
only if they trade places. Doubles partners can wear different shirts, so there the darker and the lighter one are kept
apart. On the twelve scoreboard matches used for tuning: 935 of 951 points.

rally_end_swaps returns {rally_id: swapped}, swapped = player_1 (near at the start) is at the FAR end, or None when the
outfits can't tell; scoring then follows the score instead.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

import config
import phone_colour
import serve_formation

NET_X = config.NET_POSITION_OFFSET
FRAMES_PER_RALLY = 8
SKIP_FRAMES = 150            # read on instead of jumping when the next frame is this close
WORKERS = 8                  # rallies looked at side by side

SHIRT, SHORTS = (0.20, 0.48), (0.52, 0.70)               # parts of the box's height
WEIGHT = np.array([.5, 1, 1, .35, .7, .7])               # Lab of shirt and shorts: brightness says less than colour
MIN_SPREAD = 4.0             # colours of one outfit differ at least this much between rallies
STAY = 0.97                  # chance that the ends are the same as in the rally before
MIN_TRADE = 5.0              # how clearly the outfits must trade places (real changes 5.9 or more, light 3.9 or less)
MIN_RALLIES = 6
SHORTEST = 3                 # nobody changes ends this soon after the start: a first rally that says so was misread
MIN_OUTFIT_DISTANCE = 40.0   # near and far outfit this different, and no change seen: nobody changed ends (light alone: 31)
PARTNERS = (0.2, 0.8)        # doubles: the darker and the lighter of two partners, as shares of all colours read at one end


def people_on_court(match_df, image_to_court):
    """Rows of match_df that are players on this court: one for each end and frame, two in doubles. Boxes in the picture the
    court was marked on. (table_y is no use for this: the net hides the far player's feet, which moves them sideways.)"""
    players = match_df[match_df["type"] == "player"].dropna(subset=["x1"])
    if players.empty:
        return players.index
    d = serve_formation.court_positions(players, image_to_court)
    d = d[(d.cx > -900) & d.cy.between(-380, config.TABLE_H + 400)]
    outside = (d.cy - d.cy.clip(0, config.TABLE_H)).abs()
    d = d.assign(far=d.cx >= NET_X, score=2 * d.confidence - outside / 250).sort_values("score", ascending=False)
    each = 2 if config.MATCH_TYPE == "doubles" else 1
    return d.index[d.groupby(["frame", "far"]).cumcount() < each]


def _colour(frame, box, part):
    """Median Lab colour of one part of a player's box."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = y2 - y1, x2 - x1
    if h < 20 or w < 8:
        return [np.nan] * 3
    crop = frame[max(y1 + int(part[0] * h), 0):max(y1 + int(part[1] * h), 1),
                 max(x1 + int(0.25 * w), 0):max(x1 + int(0.75 * w), 1)]
    if crop.size == 0:
        return [np.nan] * 3
    return np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float), axis=0).tolist()


def _rally_spans(events_df):
    return events_df.groupby("rally_id")["frame"].agg(["min", "max"]).sort_index()


def _outfits(video_path, people, events_df):
    """(near, far): the colours worn at each end, one row per rally (nan where nobody was seen)."""
    rallies = _rally_spans(events_df)
    by_frame = dict(list(people.groupby("frame")))
    hdr = phone_colour.is_hdr(video_path)
    looks = [(rid, int(f)) for rid, (lo, hi) in rallies.iterrows() for f in np.linspace(lo, hi, FRAMES_PER_RALLY)]

    def read(looks):
        """Each worker has the video open for itself."""
        cap, out, at = cv2.VideoCapture(str(video_path)), [], None       # at = the frame that would be read next
        try:
            for rid, f in looks:
                if f not in by_frame:
                    continue
                if at is None or not 0 <= f - at <= SKIP_FRAMES:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                else:                                      # a jump decodes from the last key picture again; reading on doesn't
                    for _ in range(f - at):
                        cap.grab()
                ok, frame = cap.read()
                at = f + 1 if ok else None
                if ok:
                    frame = phone_colour.normal(frame) if hdr else frame
                    for r in by_frame[f].itertuples():
                        box = (r.x1, r.y1, r.x2, r.y2)
                        out.append([rid, r.far] + _colour(frame, box, SHIRT) + _colour(frame, box, SHORTS))
        finally:
            cap.release()
        return out

    size = len(looks) // WORKERS + 1
    with ThreadPoolExecutor(WORKERS) as pool:
        rows = sum(pool.map(read, [looks[i:i + size] for i in range(0, len(looks), size)]), [])
    seen = pd.DataFrame(rows, columns=["rally", "far", *range(6)]).astype({colour: float for colour in range(6)})
    shares = PARTNERS if config.MATCH_TYPE == "doubles" else (0.5,)
    ends = [seen[seen.far == far].groupby("rally")[list(range(6))] for far in (False, True)]
    return [np.hstack([end.quantile(q).reindex(rallies.index).to_numpy(float) * WEIGHT for q in shares]) / len(shares) ** 0.5
            for end in ends]


def _two_groups(y):
    """Split colours into two groups, starting from two that are far apart. -> group of each"""
    d = np.linalg.norm(y[:, None] - y[None], axis=2)
    i, j = np.unravel_index(np.argsort(d.ravel())[int(0.98 * d.size)], d.shape)
    centre = np.stack([y[i], y[j]])
    for _ in range(20):
        group = np.linalg.norm(y[:, None] - centre[None], axis=2).argmin(1)
        centre = np.stack([np.median(y[group == g], 0) if (group == g).any() else centre[g] for g in (0, 1)])
    return group


def _changes(ends, z):
    """Refine z, the chance that the ends are swapped in each rally. ends: near and far colours per rally.
    -> (how well it fits, z, how clearly the outfits trade places)"""
    n = len(z)
    step = np.array([[STAY, 1 - STAY], [1 - STAY, STAY]])
    total, trade = 0.0, 0.0
    for _ in range(25):
        lead, moved = np.zeros(n), []
        for x in ends:
            seen = ~np.isnan(x).any(1)
            on, off = z * seen, (1 - z) * seen
            if min(on.sum(), off.sum()) < 2:
                continue
            y = np.nan_to_num(x)
            m1, m0 = (on[:, None] * y).sum(0) / on.sum(), (off[:, None] * y).sum(0) / off.sum()
            d1, d0 = ((y - m1) ** 2).sum(1), ((y - m0) ** 2).sum(1)
            spread = max(np.sqrt(np.median(np.minimum(d1, d0)[seen])), MIN_SPREAD)
            lead += np.where(seen, np.clip((d0 - d1) / (4 * spread ** 2), -3, 3), 0)
            moved.append(m1 - m0)
        trade = 0.0
        if len(moved) == 2:
            a, b = (np.linalg.norm(m) for m in moved)
            trade = float(-(moved[0] @ moved[1]) / max(a * b, 1e-9) * min(a, b))
        fit = np.c_[np.exp(-lead / 2), np.exp(lead / 2)]
        ahead, total = [np.array([0.5, 0.5])], 0.0
        for f in fit:
            v = (ahead[-1] @ step) * f
            total += np.log(v.sum())
            ahead.append(v / v.sum())
        back, z = np.ones(2), np.zeros(n)
        for t in range(n - 1, -1, -1):
            q = ahead[t + 1] * back
            z[t] = q[1] / q.sum()
            back = step @ (fit[t] * back)
            back /= back.sum()
    return total, z, trade


def outfit_swaps(near, far):
    """[swapped] for each rally from the colours at both ends, or None when the outfits can't tell."""
    best = None
    for x in (near, far):                         # start from the outfits at either end
        seen = ~np.isnan(x).any(1)
        if seen.sum() < MIN_RALLIES:
            continue
        z = np.full(len(x), 0.5)
        z[seen] = np.where(_two_groups(x[seen]) == 1, 0.95, 0.05)
        found = _changes((near, far), z)
        if best is None or found[0] > best[0]:
            best = found
    if best is None:
        return None
    _, z, trade = best
    if trade >= MIN_TRADE:
        print(f"[appearance] outfits trade places clearly ({trade:.0f})")
        ends = (z > 0.5).tolist()
        start = next((i for i in range(len(ends)) if len(set(ends[i:i + SHORTEST])) == 1), 0)
        return [i >= start and v != ends[start] for i, v in enumerate(ends)]
    apart = np.linalg.norm(np.nanmedian(near, axis=0) - np.nanmedian(far, axis=0))
    print(f"[appearance] no outfits trading places ({trade:.1f}); near and far differ by {apart:.0f}")
    return [False] * len(near) if apart >= MIN_OUTFIT_DISTANCE else None


def rally_end_swaps(video_path, match_df, events_df, on_court):
    """match_df: boxes in the video's own pixels; on_court: the rows people_on_court picked."""
    rallies = list(_rally_spans(events_df).index)
    people = match_df.loc[on_court]
    swapped = outfit_swaps(*_outfits(video_path, people.assign(far=people["table_x"] >= NET_X), events_df))
    if swapped is None:
        return None
    print(f"[appearance] changes of ends: {sum(a != b for a, b in zip(swapped, swapped[1:]))}")
    return dict(zip(map(int, rallies), swapped))
