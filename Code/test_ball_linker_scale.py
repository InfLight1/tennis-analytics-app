"""The linker's pixel settings scale with the video width: the same rally filmed at 4K and at 1080p
keeps the same ball frames. Run: python test_ball_linker_scale.py"""

import contextlib
import io

import ball_linker
import pandas as pd


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        raise SystemExit(1)


def rally(scale):
    """A ball flying across a 4K frame (60 px a frame) plus a still clutter box, times `scale`."""
    rows = []
    for f in range(60):
        x, y = 400 + 60 * f, 1200 - 8 * f
        rows.append(dict(frame=f, pixel_x=x * scale, pixel_y=y * scale, x1=(x - 8) * scale, y1=(y - 8) * scale,
                         x2=(x + 8) * scale, y2=(y + 8) * scale, confidence=0.6))
        rows.append(dict(frame=f, pixel_x=3000 * scale, pixel_y=300 * scale, x1=2990 * scale, y1=290 * scale,
                         x2=3010 * scale, y2=310 * scale, confidence=0.7))
    return rows


def kept(rows, w):
    with contextlib.redirect_stdout(io.StringIO()):
        out = ball_linker.link_ball_detections(rows, 60, frame_w=w)
    return [r["frame"] for r in out if r["pixel_x"] == r["pixel_x"] and r["pixel_x"] is not None]


if __name__ == "__main__":
    big = kept(rally(1.0), 3840)
    small = kept(rally(0.5), 1920)
    check(len(big) > 40, f"4K rally: ball kept on {len(big)} of 60 frames")
    check(big == small, "1080p rally keeps the same frames as 4K")
    candidates = pd.DataFrame({"frame": [13, 0, 4, 14], "pixel_x": [45, 10, 30, 55],
                               "pixel_y": [100]*4}, index=[21, 5, 9, 64])
    ids = ball_linker._link(candidates, 4, 2, 30, 0.5, 100)
    check(ids.tolist() == [1, 0, 0, 1], "gap limit inclusive, expired IDs stay unique, original order retained")
    check(not len(ball_linker._link(candidates.iloc[:0], 4, 2, 30, 0.5, 100)), "empty moving set")
