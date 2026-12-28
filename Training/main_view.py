"""Turn an uncut match from a TV production into what a phone on the fence would have recorded: one view, no graphics.

The main camera never moves, but between points the production shows close-ups, replays and boards. Those stretches become
the empty court (the usual picture of the main camera), so play keeps its real timing. Players are held still for HOLD_S
before the main camera comes back, as score_with_pauses.py does, because the production cuts back just before the serve.
"""
import subprocess
from pathlib import Path

import cv2
import numpy as np

SMALL = 80, 45
SAME_VIEW = 0.80               # how alike a frame and the usual picture are; close-ups stay under 0.4
WIPE_S, SHORTEST_S = 0.4, 1.5  # a wipe between cameras; a main view shorter than this is part of one
HOLD_S = 2.0
W, H = 1920, 1080


def _frames(src, vf, size, fmt):
    w, h = size
    n = w * h * 3 // 2 if fmt == "yuv420p" else w * h
    with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(src), "-an", "-vf", f"{vf},scale={w}:{h}:flags=area",
                           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", fmt, "-"], stdout=subprocess.PIPE) as p:
        while len(b := p.stdout.read(n)) == n:
            yield np.frombuffer(b, np.uint8)


def on_main_view(small, fps):
    """Per frame: is this the main camera? small: (frames, pixels) gray."""
    usual = np.median(small[::int(10 * fps)], axis=0)
    usual -= usual.mean()
    flat = small.astype(np.float32)
    flat -= flat.mean(axis=1, keepdims=True)
    on = flat @ usual / np.sqrt((flat ** 2).sum(axis=1) * (usual ** 2).sum() + 1e-6) > SAME_VIEW
    wipe = np.ones(2 * int(WIPE_S * fps) + 1, np.uint8)
    on = cv2.erode(on.astype(np.uint8)[None], wipe[None])[0] > 0
    for a, z in runs(on):
        if z - a < SHORTEST_S * fps:
            on[a:z] = False
    return on


def runs(on):
    """(first, one past the last) of every stretch of True"""
    edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(edge[::2], edge[1::2]))


def empty_court(src, on, fps, count=61):
    """The usual full-size picture of the main camera, as yuv420p."""
    at = np.flatnonzero(on)
    at = at[np.linspace(0, len(at) - 1, count).astype(int)]
    looks = [next(iter(_one(src, t / fps)), None) for t in at]
    return np.median([p for p in looks if p is not None], axis=0).astype(np.uint8)


def _one(src, seconds):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{seconds:.3f}", "-i", str(src), "-frames:v", "1", "-vf",
                          f"scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
    return [np.frombuffer(out, np.uint8)] if len(out) == W * H * 3 // 2 else []


def rewrite(src, dst, thin, fps, panels):
    """Write dst at fps, 1080p. thin: the ffmpeg filter that thins to fps. panels: (x, y, w, h) to gray out."""
    small = np.array(list(_frames(src, thin, SMALL, "gray")))
    on = on_main_view(small, fps)
    np.save(Path(dst).with_suffix(".on.npy"), on)
    court, hold = empty_court(src, on, fps), int(HOLD_S * fps)
    back = np.full(len(on), 10 ** 9)                       # per frame: when the main view next starts
    for a, z in reversed(runs(on)):
        back[:a] = a
    silent = Path(dst).with_suffix(".silent.mp4")
    boxes = ",".join(f"drawbox={x}:{y}:{w}:{h}:color=gray:t=fill" for x, y, w, h in panels) or "null"
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}",
                            "-r", f"{fps:.6f}", "-i", "-", "-vf", boxes, "-c:v", "libx264", "-preset", "superfast", "-crf", "17",
                            str(silent)], stdin=subprocess.PIPE)
    waiting = 0                                            # held frames owed until the main view is there
    for i, frame in enumerate(_frames(src, thin, (W, H), "yuv420p")):
        if i >= len(on):
            break
        if on[i]:
            for _ in range(waiting):
                enc.stdin.write(frame)
            waiting = 0
            enc.stdin.write(frame)
        elif back[i] - i <= hold:
            waiting += 1
        else:
            enc.stdin.write(court)
    enc.stdin.close()
    enc.wait()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(silent), "-i", str(src), "-map", "0:v", "-map", "1:a?",
                    "-c", "copy", "-movflags", "+faststart", str(dst)], check=True)
    silent.unlink()
    print(f"{Path(dst).parent.name}: main camera {100 * on.mean():.0f}% of the time, {len(runs(on))} stretches")
