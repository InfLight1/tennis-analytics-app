"""Three moments of video in one picture, for the motion ball model: blue = a moment before, green = the frame
itself, red = a moment after, each in grey. A moving ball leaves a coloured streak; things that stand still
(lights, posts, balls lying on court, painted lines) stay grey. ~1/30 s between moments at any frame rate."""
from pathlib import Path

import cv2
import numpy as np


def reads_motion(weights):
    """Motion models carry it in the file name (tennis_ball_motion.pt); the others read plain frames."""
    return "motion" in Path(str(weights)).stem


def step_of(fps):
    """Frames between the moments: 1 at 30 fps, 2 at 60 fps."""
    return max(1, int(round((fps or 30) / 30)))


def motion_image(before, now, after):
    g = lambda f: f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    return np.dstack([g(before), g(now), g(after)])


def read_frames(cap, width, k):
    """(frame, what the ball model sees) per frame: the frame shrunk to `width`, and with k > 0 the motion
    picture of frames n-k, n, n+k (at the ends the nearest frame stands in)."""
    buf, nxt, n, ended = {}, 0, 0, False
    while True:
        while not ended and nxt <= n + k:
            ok, fr = cap.read()
            if not ok:
                ended = True
                break
            if width:
                fr = cv2.resize(fr, (width, int(round(fr.shape[0] * width / fr.shape[1]))), interpolation=cv2.INTER_AREA)
            buf[nxt] = fr
            nxt += 1
        if n not in buf:
            return
        fr = buf[n]
        yield fr, (motion_image(buf[max(0, n - k)], fr, buf[min(nxt - 1, n + k)]) if k else fr)
        buf.pop(n - k, None)   # the next frame needs n + 1 - k onwards
        n += 1
