"""Racket-hit sounds from the video's audio, used only to check hits the point rules guessed (a far
player's shot hidden in a detection gap). The audio is read once, never kept or played.

Dec 15 check on the San Ramon clips: sharp sounds (above 1 kHz, 3x louder than the last second)
lined up with 22/22 and 11/11 hand-marked hits; about half the other sounds were bounces. Those
clips' audio runs ~0.4 s ahead of the picture, so the offset is found per video by lining the
sounds up with the hits the ball path shows (estimate_lag)."""

import subprocess

import numpy as np

RATE = 16000
HIGHPASS_HZ = 1000
HOP_S = 0.005
BACKGROUND_S = 1.0
MIN_RATIO = 3.0          # this many times the background loudness
MIN_SPACING_S = 0.3
MAX_LAG_FRAMES = 45
LAG_TOL_FRAMES = 3
MIN_LAG_MATCHES = 5      # fewer seen hits with a sound than this: don't trust the audio


def read_audio(video_path):
    """Mono 16 kHz samples, or None if the video has no audio."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-vn", "-ac", "1",
                        "-ar", str(RATE), "-f", "s16le", "-"], capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype=np.int16).astype(float)


def onsets(samples, fps, rate=RATE):
    """Frames (float, in video frames) of sharp sounds."""
    import pandas as pd
    import scipy.signal as sg
    b, a = sg.butter(4, HIGHPASS_HZ / (rate / 2), "high")
    x = sg.filtfilt(b, a, samples)
    hop = int(rate * HOP_S)
    energy = np.sqrt(np.convolve(x * x, np.ones(hop) / hop, "same"))[::hop]
    n_bg = int(BACKGROUND_S / HOP_S)
    background = pd.Series(energy).rolling(n_bg, center=True, min_periods=1).median().to_numpy() + 1e-6
    peaks, _ = sg.find_peaks(energy / background, height=MIN_RATIO, distance=int(MIN_SPACING_S / HOP_S))
    return peaks * HOP_S * fps


def estimate_lag(sound_frames, hit_frames):
    """Frames to add to the sounds so they line up with the picture, or None if too few hits match."""
    s, h = np.asarray(sound_frames, float), np.asarray(hit_frames, float)
    if len(s) == 0 or len(h) == 0:
        return None

    def matches(lag):
        return int(sum(np.min(np.abs(s + lag - x)) <= LAG_TOL_FRAMES for x in h))
    best = max(range(-MAX_LAG_FRAMES, MAX_LAG_FRAMES + 1), key=lambda lag: (matches(lag), -abs(lag)))
    return best if matches(best) >= MIN_LAG_MATCHES else None


def video_sound_frames(video_path, fps):
    samples = read_audio(video_path)
    return None if samples is None or len(samples) < RATE else onsets(samples, fps)
