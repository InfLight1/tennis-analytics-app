"""Hear the score being called between points ("thirty fifteen"), for score_reader.

Whisper, a speech model, is asked how likely each score is as the only thing said in every short piece of the sound. That
finds calls which are too quiet or too far away for it to write down. No single piece is trusted: score_reader weighs them all
against the course of the match, and leaves them out when they don't fit it (nobody called the score, or no phone could hear it).
The sound is listened to once; only these numbers are kept.
"""
import json
import subprocess

import numpy as np
import pandas as pd

RATE, PIECE_S, EVERY_S = 16000, 6.0, 2.5            # samples a second; how long a piece is, and how often one starts
AT_A_TIME = 4                                       # pieces the model hears together
LOOK_BACK_S = 45.0                                  # after a longer rest only its end counts
WEIGHT, CAP, CALLED = 0.5, 4.0, 0.5                 # how much a piece may say, and how often a score is called: the values that
                                                    # fitted the course of the six umpired tuning matches best
CLEAR = 1.5                                         # a call was heard: the best score fits so much better than the next one (14-46% of
                                                    # the points in eight matches where it is called, 0-13% where nobody does)
LOUDER = "highpass=f=150,dynaudnorm=f=200:g=11"     # voices far from the phone, no wind
SCORES = {                                          # (server's points, returner's points): the ways to say it, as Whisper's tokens
    (0, 1): [[5956, 18126, 13], [1958, 12, 5211, 13], [1958, 18126, 13]],                            # Love fifteen. 0-15. 0 fifteen.
    (0, 2): [[5956, 220, 392, 9340, 13], [1958, 12, 3446, 13], [1958, 220, 392, 9340, 13]],
    (0, 3): [[5956, 15815, 13], [1958, 12, 5254, 13], [1958, 15815, 13]],
    (1, 0): [[21501, 9791, 959, 13], [2119, 12, 15, 13], [2119, 959, 13]],
    (1, 1): [[21501, 9791, 439, 13], [2119, 12, 336, 13], [2119, 439, 13]],                          # Fifteen all. 15-all. 15 all.
    (1, 2): [[21501, 9791, 220, 392, 9340, 13], [2119, 12, 3446, 13], [2119, 220, 392, 9340, 13]],
    (1, 3): [[21501, 9791, 15815, 13], [2119, 12, 5254, 13], [2119, 15815, 13]],
    (2, 0): [[41490, 959, 13], [2217, 12, 15, 13], [2217, 959, 13]],
    (2, 1): [[41490, 18126, 13], [2217, 12, 5211, 13], [2217, 18126, 13]],
    (2, 2): [[41490, 439, 13], [2217, 12, 336, 13], [2217, 439, 13]],
    (2, 3): [[41490, 15815, 13], [2217, 12, 5254, 13], [2217, 15815, 13]],
    (3, 0): [[11002, 88, 959, 13], [3356, 12, 15, 13], [3356, 959, 13]],
    (3, 1): [[11002, 88, 18126, 13], [3356, 12, 5211, 13], [3356, 18126, 13]],
    (3, 2): [[11002, 88, 220, 392, 9340, 13], [3356, 12, 3446, 13], [3356, 220, 392, 9340, 13]],
    (3, 3): [[1346, 4176, 13], [47776, 13]],                                                         # Deuce. Juice.
    (4, 3): [[13634, 4370, 13], [1999, 294, 13]]}                                                    # Advantage. Ad in.
OTHER_WORDS = [[7522, 13], [5925, 13], [1044, 291, 13], [1033, 13]]                                  # Game. Out. Thank you. Okay.
KEYS = list(SCORES)
OWNER = np.array([i for i, says in enumerate(SCORES.values()) for _ in says] + [-1] * len(OTHER_WORDS))
TEXTS = [t for says in SCORES.values() for t in says] + OTHER_WORDS


# ------------------------------------------------------------------ on the GPU
def sound(video):
    """The video's sound, or None if it has none."""
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-af",
                          f"aresample=async=1:first_pts=0,{LOUDER}", "-f", "s16le", "-"], capture_output=True).stdout
    return np.frombuffer(out[:len(out) // 2 * 2], np.int16) if len(out) > 2 * RATE else None


def listen(video, weights):
    """-> one row per piece: the second it starts at and, per score, how likely it was said there (log, among the TEXTS)."""
    import torch
    import whisper_model
    x = sound(video)
    if x is None:
        return pd.DataFrame(columns=["second", *map(str, range(len(KEYS)))])
    model, begins, n = whisper_model.load(weights), np.arange(0, len(x) / RATE - 1, EVERY_S), int(PIECE_S * RATE)
    rows = []
    for k in range(0, len(begins), AT_A_TIME):
        pieces = np.zeros((len(begins[k:k + AT_A_TIME]), n), np.float32)
        for piece, t in zip(pieces, begins[k:k + AT_A_TIME]):
            s = x[int(t * RATE):][:n]
            piece[:len(s)] = s / 32768
        rows.append(whisper_model.fit(model, torch.from_numpy(pieces), TEXTS))
    said = np.concatenate(rows)
    said -= np.logaddexp.reduce(said, axis=1, keepdims=True)
    per_score = np.stack([np.logaddexp.reduce(said[:, OWNER == i], axis=1) for i in range(len(KEYS))], 1)
    return pd.DataFrame(per_score.round(3), columns=[str(i) for i in range(len(KEYS))]).assign(second=begins)


# ------------------------------------------------------------------ with the points
def add(events, pieces, fps):
    """A column "heard" on the events: per rally, what was said since the one before, as [pieces, one sum per score]."""
    events = events.drop(columns="heard", errors="ignore")
    if pieces is None or not len(pieces) or not len(events):
        return events
    spans = (events.groupby("rally_id").frame.agg(["min", "max"]) / fps).sort_values("min")
    t, said = pieces.second.to_numpy(float), np.exp(np.minimum(WEIGHT * pieces[[str(i) for i in range(len(KEYS))]].to_numpy(float), CAP))
    ends = np.r_[-np.inf, spans["max"].cummax().to_numpy()[:-1]]
    between = [np.flatnonzero((t >= max(end, start - LOOK_BACK_S) - EVERY_S / 2) & (t < start - 1.5)) for end, start in zip(ends, spans["min"])]
    heard = np.unique(np.concatenate(between))
    if not len(heard):
        return events
    said = said / said[heard].mean(0)                    # some scores sound like the noise of this court: compare each with itself
    told = {r: json.dumps([len(i), *said[i].sum(0).round(4).tolist()]) for r, i in zip(spans.index, between)}
    return events.assign(heard=events.rally_id.map(told))


def together(told):
    """One text for a point, from those of its rallies and of what was played since the point before; None if there is none."""
    rows = [json.loads(h) for h in told if isinstance(h, str)]
    return json.dumps(np.sum(rows, axis=0).round(4).tolist()) if sum(r[0] for r in rows) else None


def fits(told):
    """What such a text says about the score before the point: {score: how much better it fits than any score would}, or None."""
    if not isinstance(told, str):
        return None
    n, *said = json.loads(told)
    out = {score: 1 - CALLED + CALLED * s / n for score, s in zip(KEYS, said)}
    out[3, 4] = out[4, 3]                                # "advantage" is said for both players
    return out


def clear(fit):
    """Was a score called before this point, as far as `fits` can tell?"""
    if not fit:
        return False
    best, second = sorted((fit[k] for k in KEYS), reverse=True)[:2]
    return best > CLEAR * second
