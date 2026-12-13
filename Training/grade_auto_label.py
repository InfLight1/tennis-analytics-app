"""v1 baseline (model only): grade the auto-labeler against the hand labels (the 3 test videos, full frames only).

Usage: python Training/grade_auto_label.py [export_dir]   (default Training/roboflow_exports/v5)
Prints, per video: how many frames the labeler handles alone, how many of those it gets right, and how
the old pre-labels (model's single-picture boxes) compare. Writes Training/auto_label_grade.json for
the picture sheets (make_label_sheets.py).
"""
import collections, glob, json, os, re, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import auto_label as al  # noqa: E402

TEST_VIDEOS = ["YI9KjALM9q8", "JReOUveKesY", "VmAJb-1wqdE"]
LOCAL = "Training/batch_online_test"
OLD_PRELABEL_CONF = 0.25   # make_label_batch.py --conf default


def matches(px, py, t):
    cx, cy, bw, bh = t
    tol = max(12.0, 1.5 * max(bw, bh))   # same rule as eval_test_set.py
    return (px - cx) ** 2 + (py - cy) ** 2 <= tol ** 2


def load_truth(export):
    """{(vid, frame): [boxes in 1920x1080 px]} for full-frame test images."""
    small = lambda p: cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (160, 90)).astype(float)
    out = {}
    for f in glob.glob(os.path.join(export, "test", "images", "*.jpg")):
        vid = os.path.basename(f)[:11]
        if vid not in TEST_VIDEOS:
            continue
        fn = al.frame_no(f)
        if vid == "VmAJb-1wqdE":   # uploaded twice (full frame + far crop): keep the full one
            name = f"{vid}__Julian Nguyen_f{fn:06d}.jpg"
            full, far = os.path.join(LOCAL, vid, "full/images", name), os.path.join(LOCAL, vid, "far/images", name)
            x = small(f)
            if abs(x - small(far)).mean() < abs(x - small(full)).mean():
                continue
        lbl = f.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
        boxes = []
        for line in open(lbl) if os.path.exists(lbl) else []:
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = map(float, p[1:5])
                boxes.append((cx * al.W, cy * al.H, bw * al.W, bh * al.H))
        out[(vid, fn)] = boxes
    return out


def main():
    export = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "Training/roboflow_exports/v5"
    truth = load_truth(export)
    from ultralytics import YOLO
    model = YOLO(al.MODEL)
    cf = os.path.join(al.CACHE, "courts.json")
    courts = json.load(open(cf)) if os.path.exists(cf) and "--no-court" not in sys.argv else {}
    rows, stats, old = [], collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for vid in TEST_VIDEOS:
        video = glob.glob(f"Training/online_videos/{vid}*.mp4")[0]
        frames = sorted(fn for v, fn in truth if v == vid)
        cache = al.detect(video, frames, model)
        lc = al.detect_long(video, frames, model) if "--long" in sys.argv else None
        for fn in frames:
            t = truth[(vid, fn)]
            dets = cache["frames"][str(fn)]
            c = courts.get(vid, {})
            Hc = c.get("H") if c.get("score", 0) >= 0.85 else None
            r = al.link(dets, cache["fps"], Hc)
            if lc and r["state"] == "BALL":
                n, far, _ = al.travel({int(t): d for t, d in r["path"].items()}, lc["frames"][str(fn)], cache["fps"], Hc)
                r["long_n"], r["travel"] = n, round(far, 1)
            r.pop("path", None)
            s = stats[vid]
            if r["state"] == "BALL":
                ok = any(matches(r["box"][0], r["box"][1], b) for b in t)
                verdict = "right ball" if ok else ("wrong spot" if t else "ball on empty frame")
            elif r["state"] == "EMPTY":
                verdict = "right empty" if not t else "missed ball (called empty)"
            else:
                verdict = "unsure (to person)"
            s[verdict] += 1
            # old pre-label: top single-picture box at conf >= 0.25, accepted as is
            hi = [d for d in dets.get("0", []) if d[4] >= OLD_PRELABEL_CONF]
            o = old[vid]
            if hi:
                b = max(hi, key=lambda d: d[4])
                o["right" if any(matches(b[0], b[1], x) for x in t) else "wrong"] += 1
                o["extra boxes"] += len(hi) - 1
            else:
                o["right" if not t else "wrong"] += 1
            rows.append({"vid": vid, "frame": fn, "truth": t, "result": r, "verdict": verdict})
    json.dump(rows, open("Training/auto_label_grade.json", "w"), indent=0)

    def show(name, vids):
        s = sum((stats[v] for v in vids), collections.Counter())
        o = sum((old[v] for v in vids), collections.Counter())
        n = sum(s.values())
        auto = n - s["unsure (to person)"]
        right = s["right ball"] + s["right empty"]
        print(f"\n{name}: {n} frames")
        print(f"  handled alone: {auto} ({100 * auto / n:.0f}%), right: {right} of {auto} ({100 * right / max(auto, 1):.1f}%)")
        for k in ["right ball", "right empty", "wrong spot", "ball on empty frame", "missed ball (called empty)", "unsure (to person)"]:
            print(f"    {k:28} {s[k]}")
        print(f"  old pre-labels accepted as is: right {o['right']} of {n} ({100 * o['right'] / n:.0f}%), extra wrong boxes {o['extra boxes']}")

    show("Day/evening (YI9 + JReOU)", ["YI9KjALM9q8", "JReOUveKesY"])
    show("Night (VmAJb)", ["VmAJb-1wqdE"])
    for v in TEST_VIDEOS:
        show(v, [v])


if __name__ == "__main__":
    main()
