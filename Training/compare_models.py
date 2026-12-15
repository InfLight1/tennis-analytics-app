"""Old vs new ball model on the hand-labeled test videos, near and far side apart.

Usage: python Training/compare_models.py <old.pt> <new.pt> [--zoom]
  --zoom: the new model also looks at the far court cut out (the close-ups v5 trains on), boxes merged
  --split: like --hybrid, but inside the far-court cut-out only the NEW model's boxes count
  --hybrid: the "new" column is the OLD model on the full frame plus the NEW model on the far-court cut-out
  --exam: score on the final exam matches instead (Rudra's answers from review_labels.py --exam), per light;
          whole frame only (their courts aren't marked)
Per frame, as the app sees it (whole 1920x1080 frame, imgsz 1280):
  found      = the model's most confident box (conf >= 0.3) is on a hand-labeled ball
  any box    = some box (conf >= 0.3) is on it; the app's linker uses every box, so this is closer to the app
  false hits = frames with no ball where the model still draws a confident box
"""
import collections, glob, json, os, sys

import cv2

sys.path.insert(0, os.path.dirname(__file__))
import auto_label as al  # noqa: E402
from grade_auto_label import load_truth, matches  # noqa: E402
from half_report import half  # noqa: E402

CONF = 0.3
COURTS = json.load(open(os.path.join(al.CACHE, "courts.json")))


def far_boxes(m, fr, H):
    x0, y0, x1, y1 = al.far_box(H, al.W, al.H, 1)
    r = m(fr[y0:y1, x0:x1], conf=CONF, imgsz=al.IMGSZ, verbose=False, half=True)[0]
    return [(b[0] + x0, b[1] + y0, c) for b, c in zip(r.boxes.xywh.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())]


EXAM_LIGHT = {"b0zYvD-8PjY": "day", "FCoNsT2hgeY": "evening", "mzwn-XM7fS8": "night"}


def load_exam():
    """{(vid, frame): [boxes]} from the exam answer key; frames not answered yet, or skipped by Rudra
    (S: an edit on the frame, e.g. a person or comments), are left out."""
    out = {}
    for d in glob.glob("Training/exam_labels/*/review/decisions.json"):
        vid = d.replace("\\", "/").split("/")[-3]
        for name, a in json.load(open(d)).items():
            if a.get("skip"):
                continue
            fn = int(name.rsplit("_f", 1)[1])
            out[(vid, fn)] = [tuple(a["box"])] if a["ok"] else []
    return out


def video_of(vid):
    return (glob.glob(f"Training/online_videos/{vid}*.mp4") + glob.glob(f"Training/exam_videos/{vid}*.mp4"))[0]


def score(model_path, truth, zoom=False, zoom_path=None, split=False):
    from ultralytics import YOLO
    m = YOLO(model_path)
    zm = YOLO(zoom_path) if zoom_path else m
    st = collections.defaultdict(collections.Counter)
    caps = {}
    for (vid, fn), t in sorted(truth.items()):
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(video_of(vid))
        cap = caps[vid]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
        ok, fr = cap.read()
        fr = cv2.resize(fr, (al.W, al.H), interpolation=cv2.INTER_AREA if fr.shape[1] > al.W else cv2.INTER_CUBIC)
        if vid not in EXAM_LIGHT:
            fr = al.mask_frame(fr, vid)
        r = m(fr, conf=CONF, imgsz=al.IMGSZ, verbose=False, half=True)[0]
        boxes = [(b[0], b[1], c) for b, c in zip(r.boxes.xywh.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())]
        if zoom:
            if COURTS.get(vid, {}).get("score", 0) >= 0.85:
                if split:
                    x0, y0, x1, y1 = al.far_box(COURTS[vid]["H"], al.W, al.H, 1)
                    boxes = [b for b in boxes if not (x0 <= b[0] <= x1 and y0 <= b[1] <= y1)]
                boxes += far_boxes(zm, fr, COURTS[vid]["H"])
        exam = vid in EXAM_LIGHT
        light = EXAM_LIGHT[vid] if exam else ("night" if vid.startswith("VmA") else "day")
        if t:
            g = f"{light} ball" if exam else f"{light} {half(vid, *t[0][:2])}"
            st[g]["balls"] += 1
            if boxes and any(matches(*max(boxes, key=lambda b: b[2])[:2], x) for x in t):
                st[g]["found"] += 1
            if any(matches(*b[:2], x) for b in boxes for x in t):
                st[g]["any box"] += 1
        else:
            st[f"{light} no ball"]["frames"] += 1
            st[f"{light} no ball"]["false hits"] += bool(boxes)
    return st


def main():
    truth = load_exam() if "--exam" in sys.argv else load_truth("Training/roboflow_exports/v5")
    if not truth:
        sys.exit("no answers yet")
    zoom = "--zoom" in sys.argv
    old, new = sys.argv[1:3]
    if "--hybrid" in sys.argv or "--split" in sys.argv:
        res = {old: score(old, truth), new: score(old, truth, zoom=True, zoom_path=new, split="--split" in sys.argv)}
    else:
        res = {p: score(p, truth, zoom=zoom and i == 1) for i, p in enumerate((old, new))}
    print("balls: top box right / any box right / all;  no ball: frames with a box")
    print(f"{'group':16} {'old':>16} {'new':>16}")
    for g in sorted(set(res[old]) | set(res[new])):
        a, b = res[old][g], res[new][g]
        if "balls" in a:
            f = lambda s: f"{s['found']}/{s['any box']}/{s['balls']}"
        else:
            f = lambda s: f"{s['false hits']}/{s['frames']} wrong"
        print(f"{g:16} {f(a):>16} {f(b):>16}")
    out = "Training/exam_scores.json" if "--exam" in sys.argv else "Training/compare_models.json"
    json.dump({p: {g: dict(c) for g, c in s.items()} for p, s in res.items()}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
