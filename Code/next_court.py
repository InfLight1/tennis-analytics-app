"""
Balls of a match on the next court.

A ball on the next court is farther away than anything over our court in the same direction, so it looks smaller, and it
is seen where a ball of ours rarely is. One box can't tell; a whole track can. Checked on 12 tuning matches with a
made-up match next door (their own balls moved over by one court).
"""
import numpy as np

import ball_flight
import ball_linker
import config

COURT_TO_COURT = 1580.0              # cm between the middles of two courts side by side
SIDEWAYS, HEIGHT = 260.0, 130.0      # cm: how balls in play spread around the middle of a court, and above the ground
SIZE_PX = 3.0                        # how far one box is off the ball's size (4K px)
SAMPLE = 4000                        # boxes looked at to learn how big the ball looks in this video
PORTION = 20000                      # boxes worked on at once: an hour has hundreds of thousands
SURE = 4.0                           # log odds that a track is on the next court before it is left out
DEPTHS = np.arange(150.0, 4600.0, 40.0)


def _over_court(cam, rays, sizes, shift, a, b):
    """Log likelihood of each box when the ball is over the court `shift` cm to the side."""
    at = cam.pos + rays[:, None] * DEPTHS[None, :, None]
    x, y, z = at[..., 0], at[..., 1] - shift - ball_flight.WID / 2, at[..., 2]
    looks = a * 2 * ball_flight.R_BALL * cam.f / DEPTHS + b
    log = (-0.5 * (y / SIDEWAYS) ** 2 - np.maximum(z, 0) / HEIGHT + 2 * np.log(DEPTHS)
           - 0.5 * ((sizes[:, None] - looks) / SIZE_PX) ** 2)
    log[(x < -300) | (x > 2700) | (z < -20) | (z > 1000) | (np.abs(y) > 1100)] = -60.0
    top = log.max(1)
    return top + np.log(np.exp(log - top[:, None]).sum(1))


def _courts(cam, rays, sizes, a, b):
    """(log likelihood on our court, on the better one of the two next to it)"""
    ours, left, right = (_over_court(cam, rays, sizes, s, a, b) for s in (0.0, -COURT_TO_COURT, COURT_TO_COURT))
    return ours, np.maximum(left, right)


def _ball_size(cam, rays, sizes):
    """How big the ball looks in this video: a times its true size + b (compression and blur differ a lot)."""
    pick = np.random.default_rng(0).permutation(len(rays))[:SAMPLE]
    fits = [(np.logaddexp(*(c - k for c, k in zip(_courts(cam, rays[pick], sizes[pick], a, b), (0.0, 1.3)))).sum(), a, b)
            for a in (0.4, 0.6, 0.8, 1.0) for b in np.arange(-1.0, 13.0)]
    return max(fits)[1:]


def left_out(balls, cam):
    """Per box (4K pixels, in frame order): is it part of a track on the next court?"""
    rays, sizes = cam.rays(balls[["pixel_x", "pixel_y"]].to_numpy(float)), ball_flight.ball_size(balls)
    known = np.isfinite(sizes)
    if known.sum() < 200:
        return np.zeros(len(balls), bool)
    a, b = _ball_size(cam, rays[known], sizes[known])
    sizes = np.where(known, sizes, np.nanmedian(sizes))
    parts = np.array_split(np.arange(len(balls)), len(balls) // PORTION + 1)
    odds = np.concatenate([theirs - ours for ours, theirs in (_courts(cam, rays[p], sizes[p], a, b) for p in parts)])
    track = ball_linker.tracks(balls)
    return np.bincount(track, odds)[track] > SURE
