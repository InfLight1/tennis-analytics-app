"""Old vs new ball model on the hand-labeled test videos, near and far side apart.

Usage: python Training/compare_models.py <old.pt> <new.pt>
Per frame, as the app sees it (whole 1920x1080 frame, imgsz 1280):
  found      = the model's most confident box (conf >= 0.3) is on a hand-labeled ball
  false hits = frames with no ball where the model still draws a confident box
"""
import collections, glob, json, os, sys

import cv2

sys.path.insert(0, os.path.dirname(__file__))
import auto_label as al  # noqa: E402
from grade_auto_label import load_truth, matches  # noqa: E402
from half_report import half  # noqa: E402

CONF = 0.3


def score(model_path, truth):
    from ultralytics import YOLO
    m = YOLO(model_path)
    st = collections.defaultdict(collections.Counter)
    caps = {}
    for (vid, fn), t in sorted(truth.items()):
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(glob.glob(f"Training/online_videos/{vid}*.mp4")[0])
        cap = caps[vid]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
        ok, fr = cap.read()
        fr = al.mask_frame(cv2.resize(fr, (al.W, al.H), interpolation=cv2.INTER_AREA), vid)
        r = m(fr, conf=CONF, imgsz=al.IMGSZ, verbose=False, half=True)[0]
        boxes = [(b[0], b[1], c) for b, c in zip(r.boxes.xywh.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())]
        light = "night" if vid.startswith("VmA") else "day"
        if t:
            g = f"{light} {half(vid, *t[0][:2])}"
            st[g]["balls"] += 1
            if boxes and any(matches(*max(boxes, key=lambda b: b[2])[:2], x) for x in t):
                st[g]["found"] += 1
        else:
            st[f"{light} no ball"]["frames"] += 1
            st[f"{light} no ball"]["false hits"] += bool(boxes)
    return st


def main():
    truth = load_truth("Training/roboflow_exports/v5")
    res = {p: score(p, truth) for p in sys.argv[1:3]}
    old, new = sys.argv[1:3]
    print(f"{'group':16} {'old':>16} {'new':>16}")
    for g in sorted(set(res[old]) | set(res[new])):
        a, b = res[old][g], res[new][g]
        if "balls" in a:
            f = lambda s: f"{s['found']}/{s['balls']} ({100 * s['found'] / s['balls']:.0f}%)"
        else:
            f = lambda s: f"{s['false hits']}/{s['frames']} wrong"
        print(f"{g:16} {f(a):>16} {f(b):>16}")
    json.dump({p: {g: dict(c) for g, c in s.items()} for p, s in res.items()}, open("Training/compare_models.json", "w"), indent=1)


if __name__ == "__main__":
    main()
