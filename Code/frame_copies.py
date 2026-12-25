"""Which pictures of a video to keep, so that they are evenly spaced in time.

Ball flight needs exact timing: at 50 px a frame, a picture half a frame off puts the ball 25 px off.
- 60 fps film is thinned to 30 by keeping every second picture (even_thinning).
- A phone that films fewer pictures a second when it gets dark, or drops some, is put on an even clock (loses_time).
- Film saved at a higher rate by repeating pictures (24 fps saved as 30: every 5th frame is a copy) is rewritten
  without the copies (copy_spacing, ffmpeg's decimate).
"""
import subprocess
from fractions import Fraction

import numpy as np

W, H = 320, 180
SAMPLE_FRAMES = 150
MAX_DRIFT = 2.0          # pictures
RATES = [Fraction(n, d) for n in (24000, 30000, 48000, 60000, 120000, 240000) for d in (1000, 1001)] + [Fraction(n) for n in (25, 50, 90, 100)]


def frame_rate(times):
    """The rate a video was filmed at, from its picture times (s): not thrown off by dropped pictures, or by times
    rounded to the millisecond."""
    gaps = np.diff(np.unique(np.asarray(times, float)))
    if len(gaps) < 10:
        return None
    usual = np.median(gaps)
    usual = gaps[(gaps > 0.5 * usual) & (gaps < 1.5 * usual)].mean()
    known = min(RATES, key=lambda r: abs(float(r) * usual - 1))
    return known if abs(float(known) * usual - 1) < 5e-4 else Fraction(1 / usual).limit_denominator(1001)


def picture_times(video, seconds=60, start=""):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", f"{start}%+{seconds}",
                          "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout
    return [float(x) for x in out.replace(",", " ").split() if x != "N/A"]


def loses_time(video, seconds):
    """Do the pictures drift off an even clock? Then counting them tells the wrong time. Looks at half a minute in five places."""
    rates = []
    for q in (0.0, 0.25, 0.5, 0.75, 0.95):
        t = np.unique(picture_times(video, 30, f"{q * seconds:.2f}" if q else ""))[:-8]      # the last ones come out of order
        rate = frame_rate(t)
        if rate:
            rates.append(float(rate))
            if np.ptp(t * rates[-1] - np.arange(len(t))) > MAX_DRIFT:
                return True
    return bool(rates) and max(rates) > 1.01 * min(rates)


def even_thinning(rate, wanted, start=0.0):
    """(ffmpeg filter, new rate) keeping every nth picture of a video that starts at `start` (s). A bare fps=30 decides by
    rounding, and at 60 fps every other picture sits exactly on the edge: it then keeps pictures 3, 2 and 1 apart. Moved off
    the edge first, it can't. At the wanted rate already: moved the same, for a phone that goes on at 60 fps in brighter light."""
    n = max(round(rate / wanted), 1)
    new = Fraction(rate).limit_denominator(1001) / n
    off_edge = float(1 / new) / (2 * max(n, 2)) if n % 2 == 0 or n == 1 else 0.0
    return f"setpts=PTS-STARTPTS+{off_edge:.6f}/TB,fps={new},setpts=PTS+round({start:.6f}/TB)", float(new)


def picture_steps(video, start):
    """How much each picture differs from the one before, over SAMPLE_FRAMES frames from `start` seconds."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(video), "-map", "0:v:0",
                          "-frames:v", str(SAMPLE_FRAMES), "-vf", f"scale={W}:{H}:flags=area,format=gray",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-"], capture_output=True).stdout
    g = np.frombuffer(raw[:len(raw) // (W * H) * W * H], np.uint8).reshape(-1, W * H).astype(np.int16)
    return np.abs(np.diff(g, axis=0)).mean(1)


def spacing(steps):
    """Every how many frames a copy comes, or None. Copies change far less than their neighbours, at a steady spacing."""
    if len(steps) < 30:
        return None
    usual = np.array([np.median(steps[max(0, i - 7):i + 8]) for i in range(len(steps))])
    low = np.where(steps < 0.45 * usual)[0]
    if len(low) < len(steps) / 12:
        return None
    gap = np.diff(low)
    n = int(np.bincount(gap).argmax())
    return n if 2 <= n <= 6 and np.mean(np.abs(gap - n) <= 1) >= 0.6 else None


def copy_spacing(video, seconds):
    """Every how many frames the video repeats a picture, or None. Looks at three places: a still moment hides copies."""
    found = [n for n in (spacing(picture_steps(video, seconds * q)) for q in (.2, .5, .8)) if n]
    return max(set(found), key=found.count) if len(found) >= 2 else None
