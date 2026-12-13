"""Blind check: sure auto-labels on training videos nobody hand-labeled, as picture sheets to judge by eye.
Usage: python Training/spot_check.py <video_id> [...]  -> Training/auto_label_sheets/spot_<vid>*.jpg"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import auto_label as al
import make_label_sheets as ms



def main():
    from ultralytics import YOLO
    model = YOLO(al.MODEL)
    courts = json.load(open(os.path.join(al.CACHE, "courts.json")))
    for vid in sys.argv[1:]:
        video = glob.glob(f"Training/online_videos/{vid}*.mp4")[0]
        frames = [al.frame_no(f) for f in glob.glob(f"Training/batch_online/{vid}/label_first/images/*.jpg")]
        c = al.detect(video, frames, model); lc = al.detect_long(video, frames, model)
        Hc = courts.get(vid, {}).get("H") if courts.get(vid, {}).get("score", 0) >= 0.85 else None
        rows = []
        for fn in sorted(frames):
            r = al.link(c["frames"][str(fn)], c["fps"], Hc)
            if r["state"] == "BALL":
                n, far, _ = al.travel({int(t): d for t, d in r["path"].items()}, lc["frames"][str(fn)], c["fps"], Hc)
                r["long_n"], r["travel"] = n, round(far, 1)
            r.pop("path", None)
            rows.append({"vid": vid, "frame": fn, "result": r})
        s = [x for x in rows if al.is_sure(x["result"], c["fps"])]
        print(f"{vid}: {len(frames)} frames, {len(s)} sure ball labels")
        os.makedirs("Training/auto_label_sheets", exist_ok=True)
        json.dump(rows, open(f"Training/auto_label_sheets/spot_{vid}.json", "w"))
        ms.sheet(s, f"Training/auto_label_sheets/spot_{vid}.jpg", per=15)


if __name__ == "__main__":
    main()
