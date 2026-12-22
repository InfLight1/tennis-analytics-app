"""Spot film saved at a higher frame rate by repeating pictures (24 fps saved as 30: every 5th frame is a copy).

Ball flight needs exact timing: at 50 px a frame, a copied picture puts the ball half a frame off. The video is
rewritten without the copies (ffmpeg's decimate) before anything else reads it.
"""
import subprocess

import numpy as np

W, H = 320, 180
SAMPLE_FRAMES = 150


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
