"""Fix a video's court by hand: start from rough corners (or the court already saved), snap the court lines
onto the painted white lines, save it, and write full-size check pictures.

Usage:
  python Training/mark_court.py <vid> [--pos 0.42] [--pts "cx,cy:ix,iy;..."]
    --pts  court cm -> 1920x1080 image px pairs (4+), e.g. near-baseline and service-line corners
  Check pictures: Training/auto_label_cache/courts/<vid>_check_L.jpg / _R.jpg (full size, left/right half).
"""
import argparse, glob, json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, "Code")
import auto_label as al  # noqa: E402
import court_detect as cd  # noqa: E402

OUT = os.path.join(al.CACHE, "courts.json")


def samples(step=10.0):
    pts = []
    for (x1, y1), (x2, y2) in cd.PAINTED:
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step))
        pts += [(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t) for t in np.linspace(0, 1, n)]
    return np.array(pts)


def score(H, white):
    p = cv2.perspectiveTransform(SAMPLES.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    h, w = white.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    q = p[ok].astype(int)
    if len(q) < 50:
        return -1e9
    on = white[q[:, 1], q[:, 0]] > 0
    return on.sum() - 0.5 * (~on).sum()


def refine(H, white, anchors):
    """Move the 4 anchor court points' image positions a little at a time, keeping any move that puts more
    painted lines on white."""
    img = cv2.perspectiveTransform(anchors.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2).astype(np.float32)
    best = score(H, white)
    for step in (8, 4, 2, 1, 0.5):
        improved = True
        while improved:
            improved = False
            for k in range(8):
                for d in (step, -step):
                    t = img.copy(); t[k // 2, k % 2] += d
                    H2 = cv2.getPerspectiveTransform(anchors.astype(np.float32), t).astype(np.float64)
                    sc = score(H2, white)
                    if sc > best:
                        best, img, H, improved = sc, t, H2, True
    return H, best


def draw(fr, H):
    out = fr.copy()
    for a, b in cd.PAINTED:
        p = cv2.perspectiveTransform(np.float64([a, b]).reshape(-1, 1, 2), H).reshape(-1, 2)
        cv2.line(out, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), (255, 0, 255), 1, cv2.LINE_AA)
    return out


SAMPLES = samples()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid"); ap.add_argument("--pos", type=float, default=0.42); ap.add_argument("--pts"); ap.add_argument("--no-snap", action="store_true")
    a = ap.parse_args()
    courts = json.load(open(OUT))
    cap = cv2.VideoCapture((glob.glob(f"Training/online_videos/{a.vid}*.mp4") + glob.glob(f"Training/exam_videos/{a.vid}*.mp4") + glob.glob(f"Training/score_videos/{a.vid}.mp4") + glob.glob(f"Training/score_videos/{a.vid}*.mp4"))[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * a.pos))
    ok, fr = cap.read()
    fr = al.mask_frame(cv2.resize(fr, (al.W, al.H), interpolation=cv2.INTER_AREA), a.vid)
    if a.pts:
        pairs = [[float(v) for v in p.replace(":", ",").split(",")] for p in a.pts.split(";")]
        src = np.float32([p[:2] for p in pairs]); dst = np.float32([p[2:] for p in pairs])
        H, _ = cv2.findHomography(src, dst)
    else:
        H = np.asarray(courts[a.vid]["H"])
    white = cv2.dilate(cd.white_line_mask(fr), np.ones((3, 3), np.uint8))
    before = score(H, white)
    anchors = np.float32([[0, -137], [0, 960], [1188.5, 960], [1188.5, -137]])   # near half: always in view
    H, after = (H, before) if a.no_snap else refine(H, white, anchors)
    H /= H[2, 2]
    courts[a.vid] = {"H": H.tolist(), "score": 0.9, "manual": "rough corners by eye, snapped to the painted lines (mark_court.py)"}
    json.dump(courts, open(OUT, "w"), indent=1)
    chk = draw(fr, H)
    base = os.path.join(al.CACHE, "courts", a.vid)
    cv2.imwrite(base + "_check_L.jpg", chk[250:850, 0:1000]); cv2.imwrite(base + "_check_R.jpg", chk[250:850, 920:1920])
    print(f"{a.vid}: line fit {before:.0f} -> {after:.0f}; saved")


if __name__ == "__main__":
    main()
