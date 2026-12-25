"""When was each picture really taken? Read from the ball, for videos whose pictures are unevenly spaced in time.

A video saved at another rate than it was filmed at (60 pictures a second saved as 25: steps of 2, 3, 2, 2, 3) shows
the ball jumping ahead and falling back, and no real flight fits that. The pattern repeats every few pictures, and the
ball's path is smooth: a ball that is ahead of its neighbours' path was seen late.
"""
import numpy as np

HALF = 4                 # pictures on each side that say where the ball should be
MIN_SPEED = 16.0         # px a picture (4K): a slow ball says little about time
PATTERNS = range(2, 7)   # a pattern repeats every so many pictures
EVEN = 0.05              # share of a picture the ball may be off (middle value): what an evenly timed video shows
BETTER = 0.6             # a pattern must bring that down to this share of it
MIN_TOLD = 15
ROUNDS = 15


def slips(t, px, i, there):
    """How many pictures late each ball looks against its neighbours' path; nan when it can't be told."""
    dt = t[i] - t[:, None]
    B = np.stack([np.ones_like(dt), dt, dt * dt], -1)
    others = there & (np.arange(-HALF, HALF + 1) != 0)
    w = others.astype(float)
    for _ in range(3):
        c = np.linalg.solve(np.einsum("nki,nkj,nk->nij", B, B, w) + np.eye(3) * 1e-6, np.einsum("nki,nkc,nk->nic", B, px[i], w))
        w = others / (1 + (np.linalg.norm(np.einsum("nki,nic->nkc", B, c) - px[i], axis=2) / 12) ** 2)
    v = c[:, 1]
    speed = np.maximum(np.linalg.norm(v, axis=1), 1e-6)
    off = px - c[:, 0]
    along = (off * v).sum(1) / speed
    aside = np.sqrt(np.maximum((off ** 2).sum(1) - along ** 2, 0))
    told = (others.sum(1) >= 2 * HALF - 2) & (speed > MIN_SPEED) & (aside < 6 + 0.25 * speed) & (np.abs(along) < 1.2 * speed)
    return np.where(told, along / speed, np.nan)


def pattern(f, px):
    """How late (share of a picture) picture k was taken: the k % n-th of the n values returned. [0] = evenly timed.
    f, px: the followed ball in one stretch of play."""
    i = np.arange(len(f))[:, None] + np.arange(-HALF, HALF + 1)
    there = (i >= 0) & (i < len(f))
    i = np.clip(i, 0, len(f) - 1)
    there &= np.abs(f[i] - f[:, None]) <= HALF

    def left(s):
        return np.median(np.abs(s[np.isfinite(s)]))

    s = slips(f.astype(float), px, i, there)
    even = np.zeros(1)
    if np.isfinite(s).sum() < MIN_TOLD or left(s) < EVEN:
        return even
    best, limit = even, BETTER * left(s)
    for n in PATTERNS:
        late, k = np.zeros(n), f % n
        for _ in range(ROUNDS):
            s = slips(f + late[k], px, i, there)
            told = [s[(k == j) & np.isfinite(s)] for j in range(n)]
            late += 0.6 * np.array([np.median(x) if len(x) >= 4 else 0.0 for x in told])
            late -= late.mean()
        s = slips(f + late[k], px, i, there)
        if np.isfinite(s).sum() >= MIN_TOLD and left(s) < limit:
            best, limit = late, left(s)
    return best


def lateness(stretches, nframes):
    """Per picture of the video, how late it was taken. stretches: [(frames, ball pixels)], in order."""
    late, start = np.zeros(nframes), 0
    for k, (f, px) in enumerate(stretches):
        end = (f[-1] + stretches[k + 1][0][0]) // 2 if k + 1 < len(stretches) else nframes
        p = pattern(f, px)
        late[start:end] = p[np.arange(start, end) % len(p)]
        start = end
    return late
