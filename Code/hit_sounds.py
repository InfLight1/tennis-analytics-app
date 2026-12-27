"""What the sound of a video says about hits and bounces, for ball_flight.

A racket hit is a short pop. The ball is often hidden or too blurred to find right then, so the pop can be the best proof
that somebody hit it. The sound is cut into steps of 5 ms and 20 pitches. Small networks (hit_sounds.npz, made by
Training/train_hit_sounds.py) tell near hits, far hits and bounces from the other moments of a rally. Every court, phone and
racket sounds different, so they learn on from the match itself: from the hits and bounces the picture alone gave. Each
minute is judged by networks that have not learned from it. The sound is read once, never kept or played.
"""
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RATE, STEP, WINDOW = 24000, 120, 512                # samples: a second, a step (5 ms), what one step's pitches are read from
STEPS = RATE // STEP
PITCHES = np.geomspace(300, 11000, 21)              # Hz
SPEED = 343.0                                       # m/s
BEFORE, AFTER, NEARBY = 4, 14, 9                    # steps: looked at around a pop, and how far a pop may be from its moment
NEAR_HIT, FAR_HIT, BOUNCE, NOTHING = range(4)
PLACES = ((0.0, 100.0, NEAR_HIT), (2377.0, 100.0, FAR_HIT), (600.0, 3.3, BOUNCE), (1780.0, 3.3, BOUNCE))    # x and height, cm
FOLDS, FOLD_S = 4, 60
MIN_HITS = 20                                       # near hits the picture must give before the sound can be lined up
MIN_TOLD = 0.65                                     # near hits must be told from nothing this well, or the sound is left out:
                                                    # 0.70 to 0.96 on the tuning matches, at most 0.60 with their sound 3 s off
WEIGHTS = Path(__file__).with_name("hit_sounds.npz")


# ------------------------------------------------------------------ the sound
def loudness(video):
    """(steps, pitches) log loudness, or None for a video without sound."""
    bins = np.fft.rfftfreq(WINDOW, 1 / RATE)
    pitch = np.stack([(bins >= a) & (bins < max(b, a + 1.01 * bins[1])) for a, b in zip(PITCHES, PITCHES[1:])], 1).astype(np.float32)
    shape = np.zeros(WINDOW, np.float32)
    shape[(WINDOW - 2 * STEP) // 2:][:2 * STEP] = np.hanning(2 * STEP)
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(video), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(RATE),
           "-f", "f32le", "-"]                       # quiet where the sound starts late or has a hole, so time stays true
    out, rest = [], np.zeros(WINDOW // 2, np.float32)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
        while len(b := p.stdout.read(4 * RATE * 20)) >= 4:
            x = np.concatenate([rest, np.frombuffer(b[:len(b) // 4 * 4], np.float32)])
            n = max((len(x) - WINDOW) // STEP + 1, 0)
            if n:
                parts = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[:(n - 1) * STEP + 1:STEP]
                out.append(np.log(np.abs(np.fft.rfft(parts * shape, axis=1)).astype(np.float32) ** 2 @ pitch + 1e-9))
            rest = x[n * STEP:]
    return np.concatenate(out) if out else None


def _or_none(step, *args):
    """The sound only helps: if anything about it fails, the points are found from the picture alone."""
    try:
        return step(*args)
    except Exception as e:
        print(f"[sound] left out: {e!r}")
        return None


class Sound:
    def __init__(self, video, nets=None):
        """nets: other networks than the ones in hit_sounds.npz (to test on a match those have learned from)."""
        loud = _or_none(loudness, video)
        self.usable = loud is not None and len(loud) > 60 * STEPS and np.ptp(loud) > 1.0
        if not self.usable:
            return
        before = pd.DataFrame(loud).rolling(40, min_periods=5).median().shift(4).bfill().to_numpy(np.float32)
        self.rise = loud - before
        self.pop = np.clip(self.rise, 0, None).mean(1)
        rank = np.argsort(np.argsort(self.pop)) / len(self.pop)
        self.rare = -np.log10(1 - rank + 1e-6)      # how rare a pop this loud is in this video
        self.nets = load() if nets is None else nets

    def around(self, seconds):
        """What is heard at the loudest pop near each moment, one row of numbers each."""
        i = np.round(np.nan_to_num(seconds, nan=-1.0) * STEPS).astype(int)
        last = len(self.pop) - 1
        near = np.clip(i[:, None] + np.arange(-NEARBY, NEARBY + 1), 0, last)
        at = near[np.arange(len(i)), self.pop[near].argmax(1)]
        heard = self.rise[np.clip(at[:, None] + np.arange(-BEFORE, AFTER), 0, last)].reshape(len(i), -1)
        return np.c_[heard, np.abs(at - i) / 5, self.pop[at], 3 * self.rare[at]].astype(np.float32)

    def delay(self, seconds):
        """How much later (s) than `seconds` the pops come."""
        steps = np.arange(-120, 121)
        i = (seconds * STEPS).astype(int)[:, None] + steps
        i = i[(i[:, 0] >= 0) & (i[:, -1] < len(self.pop))]
        return steps[np.convolve(self.pop[i].mean(0), np.ones(5) / 5, "same").argmax()] / STEPS if len(i) else 0.0

    def examples(self, events, cam, seconds):
        """The events of the picture and quiet moments between them -> (numbers, kinds, seconds, delay), or None if too few."""
        t, kind = moments(events, cam, seconds)
        if (kind == NEAR_HIT).sum() < MIN_HITS:
            return None
        late = self.delay(t[kind == NEAR_HIT])
        return self.around(t + late), kind, t, late

    def evidence(self, events, cam, seconds):
        """events: ball_flight rows found without the sound. seconds: when each frame was filmed (nan: not in the video).
        -> per frame how much the sound speaks for a near hit, far hit, near bounce, far bounce (log odds against nothing),
        or None if it can't be trusted."""
        return _or_none(self._evidence, events, cam, seconds) if self.usable and len(events) else None

    def _evidence(self, events, cam, seconds):
        found = self.examples(events, cam, seconds)
        if found is None:
            return None
        numbers, kind, t, late = found
        out, tried = np.zeros((len(seconds), len(PLACES))), np.zeros((len(kind), 4))
        fold, own = (np.nan_to_num(v) // FOLD_S % FOLDS for v in (t, seconds))
        for g in range(FOLDS):
            if not (own == g).any():                # a short video
                continue
            rng = np.random.default_rng(g)
            nets = [learn(n, numbers[fold != g], kind[fold != g], rng, epochs=20, rate=1e-3, home=0.02) for n in self.nets]
            tried[fold == g] = opinion(nets, numbers[fold == g])
            for j, (x, z, k) in enumerate(PLACES):
                p = opinion(nets, self.around(seconds[own == g] + late + distance(cam, x, z) / SPEED))
                out[own == g, j] = p[:, k] - p[:, NOTHING]
        told = told_apart(tried, kind, NEAR_HIT, NOTHING)
        print(f"[sound] {1000 * late:.0f} ms late, near hits told from nothing {told:.0%}{'' if told >= MIN_TOLD else ': left out'}")
        if told < MIN_TOLD:
            return None
        end = len(self.pop) / STEPS
        out[~((seconds >= 0) & (seconds + late < end))] = 0.0         # frames that were not in the video, or have no sound
        return out


def told_apart(p, kind, a, b):
    """How often the sound of an `a` speaks more for `a` than the sound of a `b` does (0.5 = guessing)."""
    s = p[:, a] - p[:, b]
    n = (kind == a).sum()
    return (rankdata(np.r_[s[kind == a], s[kind == b]])[:n].sum() - n * (n + 1) / 2) / n / (kind == b).sum()


def distance(cam, x, z, y=411.5):
    """m from the phone"""
    return np.linalg.norm(np.stack(np.broadcast_arrays(x, y, z), -1) - cam.pos, axis=-1) / 100


def moments(events, cam, seconds):
    """(when its sound reaches the phone, kind) of every hit and seen bounce, and of the quiet moments between them."""
    ev = events[(events.event_type == "hit") | (events.event_type == "bounce") & ~events.estimated.astype(bool)].sort_values(["rally_id", "frame"])
    hit = (ev.event_type == "hit").to_numpy()
    kind = np.where(hit, np.where(ev.player_side == "near", NEAR_HIT, FAR_HIT), BOUNCE)
    x, y = (np.nan_to_num(ev[c].to_numpy(float), nan=600.0) for c in ("table_x", "table_y"))
    far = distance(cam, x, np.where(hit, 100.0, 3.3), y) / SPEED
    t = seconds[np.clip(ev.frame.to_numpy(int), 0, len(seconds) - 1)]
    times, kinds, same = [t + far], [kind], ev.rally_id.to_numpy()[1:] == ev.rally_id.to_numpy()[:-1]
    for a, b, p, q in zip(t[:-1][same], t[1:][same], far[:-1][same], far[1:][same]):
        if b - a > 0.4:
            m = np.arange(a + 0.2, b - 0.19, 0.1)
            times.append(m + p + (q - p) * (m - a) / (b - a))
            kinds.append(np.full(len(m), NOTHING))
    times, kinds = np.concatenate(times), np.concatenate(kinds)
    return times[np.isfinite(times)], kinds[np.isfinite(times)]


# ------------------------------------------------------------------ the networks: (middle, scale, w1, b1, w2, b2)
def new_net(numbers, rng, hidden=32):
    n = numbers.shape[1]
    layer = lambda a, b: (rng.uniform(-1, 1, (a, b)) / np.sqrt(a), rng.uniform(-1, 1, b) / np.sqrt(a))
    return (numbers.mean(0), numbers.std(0) + 1e-3, *layer(n, hidden), *layer(hidden, 4))


def _log_odds(net, numbers):
    middle, scale, w1, b1, w2, b2 = net
    out = np.maximum(np.clip((numbers - middle) / scale, -5, 5) @ w1 + b1, 0) @ w2 + b2
    return out - np.logaddexp.reduce(out, axis=1, keepdims=True)


def opinion(nets, numbers):
    return np.mean([_log_odds(n, numbers) for n in nets], axis=0)


def learn(net, numbers, kind, rng, epochs, rate, decay=0.0, home=0.0, batch=256):
    """Adam with weight decay; home: how strongly the weights are held to where they started. All four kinds count the same."""
    x, y = np.clip((numbers - net[0]) / net[1], -5, 5), np.eye(4)[kind]
    y = y * (len(kind) / 4 / np.maximum(y.sum(0), 1))
    start, w = net[2:], [v.copy() for v in net[2:]]
    m, s, step = [np.zeros_like(v) for v in w], [np.zeros_like(v) for v in w], 0
    for _ in range(epochs):
        for i in np.array_split(rng.permutation(len(x)), max(round(len(x) / batch), 1)):
            step += 1
            a = x[i] * (rng.random((len(i), x.shape[1])) > 0.2) / 0.8
            h = np.maximum(a @ w[0] + w[1], 0)
            keep = (rng.random(h.shape) > 0.3) / 0.7
            out = (h * keep) @ w[2] + w[3]
            p = np.exp(out - np.logaddexp.reduce(out, axis=1, keepdims=True))
            d2 = (p * y[i].sum(1, keepdims=True) - y[i]) / y[i].sum()
            d1 = (d2 @ w[2].T) * keep * (h > 0)
            for k, g in enumerate((a.T @ d1, d1.sum(0), (h * keep).T @ d2, d2.sum(0))):
                g = g + 2 * home * (w[k] - start[k])
                m[k], s[k] = 0.9 * m[k] + 0.1 * g, 0.999 * s[k] + 0.001 * g * g
                w[k] = w[k] * (1 - rate * decay) - rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8)
    return (*net[:2], *w)


def save(nets, path=WEIGHTS):
    np.savez_compressed(path, **{f"{i}_{k}": v.astype(np.float32) for i, net in enumerate(nets) for k, v in enumerate(net)})


def load(path=WEIGHTS):
    with np.load(path) as f:
        return [tuple(f[f"{i}_{k}"].astype(float) for k in range(6)) for i in range(len(f.files) // 6)]
