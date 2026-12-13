"""Find the main court once per online video (court finder on several frames, best fit kept).

Usage: python Training/find_courts.py [video ids...]   (default: every video in Training/online_videos)
Writes Training/auto_label_cache/courts.json ({vid: {"H": court->image at 1920x1080, "score": ..}}) and an
overlay picture per video in Training/auto_label_cache/courts/ to check by eye.
"""
import glob, json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, "Code")
import auto_label as al  # noqa: E402
import court_detect as cd  # noqa: E402

OUT = os.path.join(al.CACHE, "courts.json")


def main():
    vids = sys.argv[1:] or sorted({os.path.basename(v)[:11] for v in glob.glob("Training/online_videos/*.mp4")})
    courts = json.load(open(OUT)) if os.path.exists(OUT) else {}
    os.makedirs(os.path.join(al.CACHE, "courts"), exist_ok=True)
    for vid in vids:
        cap = cv2.VideoCapture((glob.glob(f"Training/online_videos/{vid}*.mp4") + glob.glob(f"Training/exam_videos/{vid}*.mp4"))[0])
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        best = None
        for k in range(1, 12):
            cap.set(cv2.CAP_PROP_POS_FRAMES, n * k // 12)
            ok, fr = cap.read()
            if not ok:
                continue
            fr = al.mask_frame(cv2.resize(fr, (al.W, al.H), interpolation=cv2.INTER_AREA), vid)
            r = cd.detect_court(fr)
            if r["H"] is not None and (best is None or r["score"] > best[0]["score"]):
                best = (r, fr)
        if not best:
            print(vid, "no court found"); continue
        r, fr = best
        courts[vid] = {"H": np.asarray(r["H"]).tolist(), "score": r["score"]}
        cv2.imwrite(os.path.join(al.CACHE, "courts", f"{vid}.jpg"), cv2.resize(cd.draw(fr.copy(), r), (960, 540)))
        print(vid, "score", r["score"], "ok" if r["ok"] else "LOW")
    json.dump(courts, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
