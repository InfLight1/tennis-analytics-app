"""Was the video really cut here? A player who jumps in the tracking (serve_formation.cuts) can be a cut, or somebody else
walking past. At a real cut the whole picture changes at once, shadows, trees and people, far more than between the frames
around it. Seen very small, so that the fine detail a video refreshes at its key frames does not count."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

SIZE = (32, 18)
AT_ONCE = 8                          # places looked at together: each one opens the video, and 4K takes a lot of memory
AROUND, NEAR = 8, 3                  # frames read before the suspected cut, and how far off the cut itself may be
TIMES, MORE = 3.5, 0.22              # how many times more the picture changes, and by how many grey levels more. 95% of the
                                     # cuts in edited videos: at least 4.5 and 0.36; of the key frames: at most 2.9 and 0.10


def stands_out(change, at, off):
    """change: how much each picture differs from the one before it. Is there a cut at `at`, or up to `off` places from it?"""
    here = np.zeros(len(change), bool)
    here[at - off:at + off + 1] = True
    return bool(change[here].max() > max(TIMES * np.median(change[~here]), change[~here].max() + MORE))


def is_cut(video, frame):
    if frame < AROUND:
        return False
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame - AROUND)
    pictures = []
    for _ in range(2 * AROUND):
        ok, picture = cap.read()
        if not ok:
            break
        pictures.append(cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32), SIZE, interpolation=cv2.INTER_AREA))
    cap.release()
    if len(pictures) < 2 * AROUND:
        return False
    return stands_out(np.abs(np.diff(np.stack(pictures), axis=0)).mean((1, 2)), AROUND - 1, NEAR - 1)


def real_cuts(video, suspects, workers=1):
    with ThreadPoolExecutor(max(1, min(workers, AT_ONCE))) as pool:
        return [f for f, cut in zip(suspects, pool.map(lambda f: is_cut(video, f), suspects)) if cut]
