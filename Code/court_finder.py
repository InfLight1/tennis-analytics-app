"""Finds the court in a picture by itself, sure enough to be used without anybody marking it.

court_detect.py fits the flat court to the white lines. That alone mixes lines up: a service line passes for the baseline, the
net for the far one. Here its best guesses are tried as real cameras (court_camera.py), which also know how high the net is and
that sidelines end at the baseline. The court that explains the picture best wins, sharpened to the pixel.

find_court(frame) -> "ok", "score" (share of the lines and net explained), "points", "H", as from court_detect.detect_court.
find_camera(image) -> the camera (court_camera.Camera) behind a 4K picture, or None.
"""
import cv2
import numpy as np

import court_camera
import court_detect

WIDTH = 3840                # the 3D step works in 4K pixels
GUESSES = 80                # flat guesses looked at in 3D
SHARPEN = 8                 # so many of them, the most promising first
CLEAR = 0.93                # explains the picture so well that no other guess is tried
ENOUGH = 0.7                # found: right courts explain 71% and more, wrong ones up to 63%
ENOUGH_AGREED = 0.55        # the same when the flat court alone was found there as well (faint lines, somebody in the way)
SAME_PLACE = 30             # 4K pixels
GROUND = np.array([(x, y, 0.0) for x, y in court_detect.POINTS.values()])
GO_ON = 0.5                 # share of the ground behind the baseline with lines on it that is no accident


def _explained(cam, found, within=3):
    go_on = court_camera.sidelines_go_on(cam, found, within)
    return court_camera.coverage(cam, found, within) - (0.5 * go_on if go_on > GO_ON else 0.0)      # some stripes lie anywhere


def _best(image):
    """The best camera (None: no court to be seen), with .coverage and .sure, and its points in the picture."""
    flat = court_detect.detect_court(image, others=GUESSES)
    if flat["H"] is None:
        return None, None
    found = court_camera.stripes(image)

    def camera(H, **how):
        H = np.diag([1920 / WIDTH, 1920 / WIDTH, 1.0]) @ H
        return court_camera.from_homography(H / H[2, 2], (WIDTH, image.shape[0]), **how)

    guesses = []
    for H in [flat["H"], *flat["others"]]:
        rough = camera(H, most=15)
        if court_camera.possible(rough):
            guesses.append((_explained(rough, found, within=12), len(guesses), H))
    best, share = None, 0.0
    for _, _, H in sorted(guesses, reverse=True)[:SHARPEN]:
        cam = court_camera.refine(camera(H), image)
        explained = _explained(cam, found)
        if court_camera.possible(cam) and explained > share:
            best, share = cam, explained
        if share >= CLEAR:
            break
    if best is None:
        return None, None
    points = best.project(GROUND)[0]
    agreed = flat["ok"] and np.abs(points - np.array(list(flat["points"].values()))).max() < SAME_PLACE
    best.coverage, best.sure = share, share >= (ENOUGH_AGREED if agreed else ENOUGH)
    return best, points


def find_camera(image):
    cam, _ = _best(image)
    return cam if cam is not None and cam.sure else None


def find_court(frame):
    h, w = frame.shape[:2]
    image = frame if w == WIDTH else cv2.resize(frame, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_CUBIC)
    cam, points = _best(image)
    if cam is None:
        return {"ok": False, "score": 0.0, "points": None, "H": None}
    points = points * w / WIDTH
    return {"ok": bool(cam.sure), "score": round(cam.coverage, 3), "H": cv2.findHomography(GROUND[:, :2], points)[0],
            "points": {k: [round(float(x), 1), round(float(y), 1)] for k, (x, y) in zip(court_detect.POINTS, points)}}
