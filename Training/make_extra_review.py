"""Every ball, step 1: auto-labeled training pictures carry one ball each, so any other moving ball in them
(a spare ball tossed back, one bounced before a serve, a ball rolling away) teaches the model "not a ball".
This runs the motion model on those pictures and lists every box the labels don't have, for Rudra's one-key
check. His Y and click answers become extra ball labels in build_dataset_m1.py; N leaves the picture as it is.
Test and exam videos are never in the training set, so they never appear here.

The motion model learned from these very labels, so it tends to skip the extra balls; --plain <model.pt> adds a
second model run on the plain pictures (the live model never trained on these matches) and lists its boxes too.

Only boxes over something that moves are listed (MOVING: colour gap in the motion picture; lights, posts and balls
lying still stay grey there): the rule is every moving ball, and the plain model alone listed ~4,200 boxes, mostly still things.

Usage: python Training/make_extra_review.py <motion model.pt> [conf=0.25] [--plain Models/tennis_ball_v1.pt]
  -> Training/extra_review/<vid>/review/{images/,review.json}; check with `review_labels.py --extra`.
  Count his answers: python Training/make_extra_review.py --score
"""
import collections, glob, json, os, re, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from grade_auto_label import matches  # noqa: E402

M1 = "Training/datasets/ball_m1"
PLAIN = "Training/datasets/ball_v5"   # same pictures before the motion step: what Rudra looks at
ROOT = "Training/extra_review"
W, H = 1920, 1080
MOVING = 30   # largest colour gap (0-255) near the box in the motion picture; picked from the gap spread, Dec 16
NAME = re.compile(r"(?:sure_near|sure|reviewed)_r\d+_(.{11})_f(\d{6})")


def labels_of(path):
    out = []
    for line in open(path) if os.path.exists(path) else []:
        p = line.split()
        if len(p) == 5:
            out.append((float(p[1]) * W, float(p[2]) * H, float(p[3]) * W, float(p[4]) * H))
    return out


def moving(img, box):
    x, y, w, h = box
    r = int(max(w, h, 8))
    p = img[max(0, int(y - r)):int(y + r) + 1, max(0, int(x - r)):int(x + r) + 1].astype(np.int16)
    return max(int(np.abs(p[..., a] - p[..., b]).max()) for a, b in ((0, 1), (0, 2), (1, 2))) >= MOVING


def pictures():
    """{(vid, frame): [(split, base)]}: v5 repeats scarce frames under other names, so one frame can have several."""
    out = collections.defaultdict(list)
    for split in ("train", "valid"):
        for p in sorted(glob.glob(f"{M1}/{split}/images/*.jpg")):
            base = os.path.basename(p)[:-4]
            m = NAME.match(base)
            if m:
                out[(m.group(1), int(m.group(2)))].append((split, base))
    return out


def make(model_path, conf, plain_path=None):
    from ultralytics import YOLO
    model = YOLO(model_path)
    plain = YOLO(plain_path) if plain_path else None
    pics = pictures()
    by_vid = collections.defaultdict(list)
    n_frames = 0
    for (vid, fn), bases in sorted(pics.items()):
        split, base = bases[0]
        mimg = cv2.imread(f"{M1}/{split}/images/{base}.jpg")
        r = model.predict(mimg, imgsz=1280, conf=conf, verbose=False)[0]
        boxes = list(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()))
        if plain is not None:
            rp = plain.predict(f"{PLAIN}/{split}/images/{base}.jpg", imgsz=1280, conf=conf, verbose=False)[0]
            boxes += list(zip(rp.boxes.xyxy.tolist(), rp.boxes.conf.tolist()))
        have = labels_of(f"{M1}/{split}/labels/{base}.txt")
        extra = []
        for (x1, y1, x2, y2), c in sorted(boxes, key=lambda b: -b[1]):
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if (not any(matches(cx, cy, t) for t in have) and not any(matches(cx, cy, e["box"]) for e in extra)
                    and moving(mimg, (cx, cy, x2 - x1, y2 - y1))):
                extra.append({"box": [round(cx, 1), round(cy, 1), round(x2 - x1, 1), round(y2 - y1, 1)], "conf": round(c, 3)})
        n_frames += 1
        if extra:
            by_vid[vid].append((fn, bases, have, extra))
        if n_frames % 500 == 0:
            print(f"{n_frames}/{len(pics)} frames checked", flush=True)
    total = 0
    for vid, rows in sorted(by_vid.items()):
        out = f"{ROOT}/{vid}/review"
        os.makedirs(f"{out}/images", exist_ok=True)
        items = []
        for fn, bases, have, extra in rows:
            split, base = bases[0]
            img = cv2.imread(f"{PLAIN}/{split}/images/{base}.jpg")
            if img is None:
                continue
            cv2.imwrite(f"{out}/images/{vid}_f{fn:06d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            for j, e in enumerate(sorted(extra, key=lambda e: -e["conf"])):
                items.append({"name": f"{vid}_f{fn:06d}_b{j}", "image": f"{vid}_f{fn:06d}", "box": e["box"],
                              "conf": e["conf"], "side": "xb", "frame": fn, "labeled": [list(map(lambda v: round(v, 1), t)) for t in have],
                              "pictures": [f"{s}/{b}" for s, b in bases]})
        json.dump(items, open(f"{out}/review.json", "w"), indent=0)
        total += len(items)
        print(f"{vid}: {len(items)} extra boxes on {len(rows)} frames", flush=True)
    print(f"{total} extra boxes on {sum(len(r) for r in by_vid.values())} of {n_frames} training frames")


def approved():
    """{(split, base): [box px]} extra balls Rudra said yes to (Y or a click), for the dataset builder."""
    out = collections.defaultdict(list)
    for rj in glob.glob(f"{ROOT}/*/review/review.json"):
        dp = os.path.join(os.path.dirname(rj), "decisions.json")
        dec = json.load(open(dp)) if os.path.exists(dp) else {}
        for it in json.load(open(rj)):
            d = dec.get(it["name"])
            if d and d["ok"] and not d.get("skip") and d.get("box"):
                for pic in it["pictures"]:
                    split, base = pic.split("/")
                    out[(split, base)].append(d["box"])
    return out


def score():
    st = collections.Counter()
    for rj in sorted(glob.glob(f"{ROOT}/*/review/review.json")):
        dp = os.path.join(os.path.dirname(rj), "decisions.json")
        dec = json.load(open(dp)) if os.path.exists(dp) else {}
        for it in json.load(open(rj)):
            d = dec.get(it["name"])
            st["not answered" if d is None else "skipped" if d.get("skip") else "not a moving ball" if not d["ok"]
               else "moving ball (ring)" if d["box"][:2] == it["box"][:2] else "moving ball (clicked)"] += 1
    print(dict(st))


if __name__ == "__main__":
    if "--score" in sys.argv:
        score()
    else:
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        plain = sys.argv[sys.argv.index("--plain") + 1] if "--plain" in sys.argv else None
        if plain:
            args.remove(plain)
        make(args[0], float(args[1]) if len(args) > 1 else 0.25, plain)
