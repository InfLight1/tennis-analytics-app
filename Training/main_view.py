"""Turn an uncut match from a TV production into what a phone on the fence would have recorded: one view, no graphics.

The main camera never moves, but between points the production shows close-ups, replays and boards. Those stretches become
the empty court (the usual picture of the main camera), so play keeps its real timing. That goes for replays from the main
camera too, which look like a second point. Players are held still for HOLD_S before the main camera comes back, as
score_with_pauses.py does, because the production cuts back just before the serve.
"""
import subprocess
from pathlib import Path

import cv2
import numpy as np

SMALL = 80, 45
SAME_VIEW = 0.60               # how alike the lines of a frame and of the usual picture are; close-ups stay under 0.2, title
                               # cards over the court under 0.6
WIPE_S, SHORTEST_S = 0.4, 1.5  # a wipe between cameras; a main view shorter than this is part of one
HOLD_S = 2.0
LOOK, LOOK_FPS = (192, 108), 10        # the pictures that are searched for replays
LOOK_ROWS = slice(4, 88)               # ... without the scoreboard at the bottom, which already shows the new score
REPLAY_S = 1.2, 30.0                   # how long a replay is
EARLIER_S = 5.0, 60.0                  # ... and how long after the point it starts
SPEEDS = np.arange(0.40, 1.07, 0.02)   # ... and how fast it is; mostly 0.6 to 0.8
NOISE = 10                             # gray levels between two copies of the same picture
SAME, MOVED = 0.2, 1.15                # a replay differs by less than this, and by so many times more when shifted by a second
W, H = 1920, 1080


def _frames(src, vf, size, fmt):
    w, h = size
    n = w * h * 3 // 2 if fmt == "yuv420p" else w * h
    with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(src), "-an", "-vf", f"{vf},scale={w}:{h}:flags=area",
                           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", fmt, "-"], stdout=subprocess.PIPE) as p:
        while len(b := p.stdout.read(n)) == n:
            yield np.frombuffer(b, np.uint8)


def _lines(small):
    """Per picture its steps in brightness from one pixel to the next, all pictures equally strong: the lines of the court
    stay the same when the sun and the shadows move. small: (pictures, pixels) gray."""
    w, h = SMALL
    look = small.reshape(-1, h, w).astype(np.float32)[:, :, :w // 2 - 1]
    steps = [np.clip(np.diff(look, axis=k), -25, 25).reshape(len(look), -1) for k in (1, 2)]
    flat = np.concatenate(steps, axis=1)
    flat -= flat.mean(axis=1, keepdims=True)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)


def _main_looks(lines):
    """One usual picture per minute of the main camera, as (minutes, pixels). lines: one picture per second."""
    some, minute = lines[::5], np.arange(0, len(lines), 5) // 60
    alike = some @ some.T > SAME_VIEW
    comes_back = sum(alike[:, minute == m].any(axis=1).astype(int) for m in np.unique(minute))      # a title card can stay for longer
    on = lines @ np.median(some[alike[comes_back.argmax()]], axis=0) > SAME_VIEW * 0.9
    for _ in range(20):                                    # from there on to the minutes with another light
        there = np.flatnonzero(on)
        looks = []
        for middle in np.arange(30, len(lines) + 30, 60):
            usual = np.median(lines[there[np.abs(there - middle).argsort()[:120]]], axis=0)
            looks.append(usual / np.linalg.norm(usual))
        before, on = on, np.concatenate([lines[60 * m:60 * m + 60] @ u for m, u in enumerate(looks)]) > SAME_VIEW
        if (on == before).all():
            break
    return np.array(looks)


def on_main_view(small, fps):
    """Per frame: is this the main camera? small: (frames, pixels) gray."""
    looks = _main_looks(_lines(small[np.arange(0, len(small), fps).astype(int)]))
    on = np.zeros(len(small), bool)
    for m, usual in enumerate(looks):
        part = slice(int(np.ceil(60 * m * fps)), int(np.ceil(60 * (m + 1) * fps)) if m + 1 < len(looks) else len(small))
        on[part] = _lines(small[part]) @ usual > SAME_VIEW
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


def replays(look, on):
    """(first, one past the last) picture of every stretch of the main view that shows an earlier one again, all of it and
    at one speed. look: (pictures, rows, columns) gray at LOOK_FPS; on: per picture, is this the main camera?"""
    look = look[:, LOOK_ROWS][:, ::2, ::2].reshape(len(look), -1).astype(np.int16)
    out = []
    for a, z in runs(on):
        first, gap = max(0, a - int(EARLIER_S[1] * LOOK_FPS)), int(EARLIER_S[0] * LOOK_FPS)
        if not REPLAY_S[0] <= (z - a) / LOOK_FPS <= REPLAY_S[1] or a - first < 2 * gap:
            continue
        at = np.linspace(2, z - a - 3, 16).round().astype(int)
        cost = np.stack([(np.abs(look[first:a] - look[a + i]) - NOISE).clip(0).mean(axis=1) for i in at])
        cost[:, ~on[first:a]] = 99.0
        best, sharp = SAME, 0.0
        for speed in SPEEDS:
            back = np.round((at - at[0]) * speed).astype(int)
            count = a - first - back[-1]
            if count < LOOK_FPS:
                continue
            fit = np.sort([c[b:b + count] for c, b in zip(cost, back)], axis=0)[:12].mean(axis=0)     # a quarter may be off
            k = int(fit[:min(count, a - first - gap)].argmin())
            if fit[k] < best:
                shifted = [fit[j] for j in (k - 10, k - 7, k + 7, k + 10) if 0 <= j < count]
                best, sharp = fit[k], min(shifted) / (fit[k] + 0.03)
        if sharp > MOVED:                                  # an empty court looks the same at any other time as well
            out.append((a, z))
    return out


def without_replays(src, on, fps):
    """on, without the stretches that the main camera shows a second time"""
    look = np.array(list(_frames(src, f"fps={LOOK_FPS}", LOOK, "gray"))).reshape(-1, LOOK[1], LOOK[0])
    at = np.minimum((np.arange(len(look)) / LOOK_FPS * fps).astype(int), len(on) - 1)
    on = on.copy()
    for a, z in replays(look, on[at]):
        on[int((a - 2) / LOOK_FPS * fps):int((z + 2) / LOOK_FPS * fps)] = False
    return on


def nobody_there(on, fps):
    """Per frame of the video that rewrite makes: is it only the empty court?"""
    back = np.full(len(on), 10 ** 9)                       # when the main view next starts
    for a, z in reversed(runs(on)):
        back[:a] = a
    return ~on & (back - np.arange(len(on)) > int(HOLD_S * fps))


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
    on = without_replays(src, on_main_view(small, fps), fps)
    np.save(Path(dst).with_suffix(".on.npy"), on)
    court, empty = empty_court(src, on, fps), nobody_there(on, fps)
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
        elif empty[i]:
            enc.stdin.write(court)
        else:
            waiting += 1
    enc.stdin.close()
    enc.wait()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(silent), "-i", str(src), "-map", "0:v", "-map", "1:a?",
                    "-c", "copy", "-movflags", "+faststart", str(dst)], check=True)
    silent.unlink()
    print(f"{Path(dst).parent.name}: main camera {100 * on.mean():.0f}% of the time, {len(runs(on))} stretches")
