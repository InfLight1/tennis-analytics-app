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
    """The rate a video was filmed at, from the picture times (s) of its first minute: not thrown off by dropped pictures,
    or by times rounded to the millisecond."""
    t = np.unique(np.asarray(times, float))
    gaps = np.diff(t[t < t[0] + 60]) if len(t) else t
    if len(gaps) < 10:
        return None
    usual = np.median(gaps)
    usual = gaps[(gaps > 0.5 * usual) & (gaps < 1.5 * usual)].mean()
    known = min(RATES, key=lambda r: abs(float(r) * usual - 1))
    return known if abs(float(known) * usual - 1) < 5e-4 else Fraction(1 / usual).limit_denominator(1001)


def picture_times(video):
    """When its pictures are shown (s), in the order they are stored. A video trimmed on a phone still holds some pictures from
    before its start (below 0 s), which are never shown. 6 GB took 8 s."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0",
                          str(video)], capture_output=True, text=True).stdout
    return [t for t in (float(x) for x in out.replace(",", " ").split() if x != "N/A") if t >= 0]


def loses_time(times, fps):
    """Do the pictures drift off an even clock of fps? Then counting them tells the wrong time. times: all of picture_times."""
    return bool(len(times) and np.ptp(np.sort(times) * fps - np.arange(len(times))) > MAX_DRIFT)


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
    """Every how many frames a copy comes, or None. Copies change far less than their neighbours. A saved video spaces them
    a little unevenly (4, 6, 5 apart), so the answer is the n with exactly one copy in most stretches of n pictures: that is
    what ffmpeg's decimate takes out."""
    if len(steps) < 30:
        return None
    usual = np.array([np.median(steps[max(0, i - 7):i + 8]) for i in range(len(steps))])
    copy = steps < 0.45 * usual
    if copy.mean() < 1 / 12:
        return None
    one_each = {n: np.mean(np.convolve(copy, np.ones(n), "valid") == 1) for n in range(2, 13)}
    n = max(one_each, key=one_each.get)
    return n if n <= 6 and one_each[n] >= 0.6 else None


def copy_spacing(video, seconds):
    """Every how many frames the video repeats a picture, or None. Looks at three places: a still moment hides copies."""
    found = [n for n in (spacing(picture_steps(video, seconds * q)) for q in (.2, .5, .8)) if n]
    return max(set(found), key=found.count) if len(found) >= 2 else None
