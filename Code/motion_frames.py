"""Three moments of video in one picture, for the motion ball model: blue = a moment before, green = the frame
itself, red = a moment after, each in grey. A moving ball leaves a coloured streak; things that stand still
(lights, posts, balls lying on court, painted lines) stay grey. ~1/30 s between moments at any frame rate."""
import cv2
import numpy as np


def step_of(fps):
    """Frames between the moments: 1 at 30 fps, 2 at 60 fps."""
    return max(1, int(round((fps or 30) / 30)))


def motion_image(before, now, after):
    g = lambda f: f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    return np.dstack([g(before), g(now), g(after)])
