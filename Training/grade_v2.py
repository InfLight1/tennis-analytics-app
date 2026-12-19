"""Auto-labeler v2 on the hand-labeled test frames: model + zoomed far court + motion blobs, then gap filling
from a sure path through the frame. Writes Training/auto_label_grade_v2.json (read by half_report.py).
Usage: python Training/grade_v2.py [--no-motion] [--no-zoom]
       python Training/grade_v2.py --cached   # grade the existing results without model inference"""
import glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import auto_label as al
from grade_auto_label import load_truth, matches, TEST_VIDEOS

def report(rows):
    for vid in TEST_VIDEOS:
        fps = json.load(open(os.path.join(al.CACHE, f"{vid}.long.json")))["fps"]
        labeled = [r for r in rows if r["vid"] == vid and r["result"].get("box")]
        for title, rule in (("path", al.is_sure), ("training", al.training_sure)):
            accepted = [r for r in labeled if rule(r["result"], fps)]
            hits = sum(r["verdict"] == "right ball" for r in accepted)
            print(f"{vid} {title}: {hits}/{len(accepted)} right")


def main():
    if "--cached" in sys.argv:
        return report(json.load(open("Training/auto_label_grade_v2.json")))
    use_motion, use_zoom = "--no-motion" not in sys.argv, "--no-zoom" not in sys.argv
    truth = load_truth("Training/roboflow_exports/v5")
    courts = json.load(open(os.path.join(al.CACHE, "courts.json")))
    from ultralytics import YOLO
    model = YOLO(al.MODEL)
    rows = []
    for vid in TEST_VIDEOS:
        video = glob.glob(f"Training/online_videos/{vid}*.mp4")[0]
        frames = sorted(fn for v, fn in truth if v == vid)
        Hc = courts[vid]["H"] if courts.get(vid, {}).get("score", 0) >= 0.85 else None
        lc = al.detect_long(video, frames, model)
        ex = al.detect_extra(video, frames, Hc, model)
        for fn in frames:
            r = al.label_frame(lc["frames"][str(fn)], ex["frames"][str(fn)], lc["fps"], Hc, use_motion, use_zoom)
            t = truth[(vid, fn)]
            if r.get("box"):
                ok = any(matches(r["box"][0], r["box"][1], b) for b in t)
                verdict = "right ball" if ok else ("wrong spot" if t else "ball on empty frame")
            else:
                verdict = "no label"
            rows.append({"vid": vid, "frame": fn, "truth": t, "result": r, "verdict": verdict})
    json.dump(rows, open("Training/auto_label_grade_v2.json", "w"))
    report(rows)


if __name__ == "__main__":
    main()
