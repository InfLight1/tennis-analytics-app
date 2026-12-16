"""The app's wrong boxes on exam and test frames that have no ball in play, for Rudra's check: is the ring on a
real ball (a spare ball, one in a hand, one rolling away) or on something that is not a ball? Splits the
"wrong boxes" into balls the answer key leaves out on purpose and real mistakes. Uses the cached model boxes
from app_view_eval.py, so no model runs here.

Usage: python Training/make_wrongbox_review.py [tag=m2]
  -> Training/wrongbox_review/<vid>/review/{images/,review.json}; check with `review_labels.py --wrongbox`.
  Score his answers: python Training/make_wrongbox_review.py --score
"""
import collections, glob, json, os, sys

import cv2

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Code"))
import app_view_eval as av  # noqa: E402

ROOT = "Training/wrongbox_review"


def wrong_frames(tag, exam):
    """[(vid, frame, window, (x, y))] where the answer key says no ball but the app's ball path has one."""
    by_vid, cands, fps = av.load(None, exam, tag)
    out = []
    for vid, truth in by_vid.items():
        c_all = cands[vid]
        for wi, (fn, t) in enumerate(sorted(truth.items())):
            c = c_all[c_all["window"] == wi]
            if t or not len(c):
                continue
            off = int(fn - c["frame"].min())
            row = av.filled(av.link_scaled(c.assign(frame=c["frame"] - c["frame"].min()), fps[vid]), fps[vid]).get(off, {"pixel_x": None})
            if row["pixel_x"] is not None:
                out.append((vid, fn, wi, (row["pixel_x"], row["pixel_y"])))
    return out


def make(tag):
    for exam in (True, False):
        frames = wrong_frames(tag, exam)
        by_vid = collections.defaultdict(list)
        for f in frames:
            by_vid[f[0]].append(f)
        for vid, fs in by_vid.items():
            meta = json.load(open(f"{av.CACHE}/windows/{vid}.json"))
            cap = cv2.VideoCapture(f"{av.CACHE}/windows/{vid}.mp4")
            out = f"{ROOT}/{vid}/review"
            os.makedirs(f"{out}/images", exist_ok=True)
            items = []
            for _, fn, wi, (x, y) in fs:
                win = meta["windows"][wi]
                cap.set(cv2.CAP_PROP_POS_FRAMES, win["pos"] + fn - win["start"])
                ok, img = cap.read()
                if not ok:
                    continue
                name = f"{vid}_f{fn:06d}"
                cv2.imwrite(f"{out}/images/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                items.append({"name": name, "box": [round(x, 1), round(y, 1), 12, 12], "side": "wb", "frame": fn,
                              "set": "exam" if exam else "test"})
            json.dump(items, open(f"{out}/review.json", "w"), indent=0)
            print(f"{vid} ({'exam' if exam else 'test'}): {len(items)} wrong-box frames", flush=True)


def score():
    st = collections.defaultdict(collections.Counter)
    for rj in sorted(glob.glob(f"{ROOT}/*/review/review.json")):
        vid = rj.replace("\\", "/").split("/")[-3]
        dp = f"{ROOT}/{vid}/review/decisions.json"
        dec = json.load(open(dp)) if os.path.exists(dp) else {}
        g = f"{json.load(open(rj))[0]['set']} {av.light_of(vid)} {vid}"
        for it in json.load(open(rj)):
            d = dec.get(it["name"])
            if d is None:
                st[g]["not answered"] += 1
            elif d.get("skip"):
                st[g]["skipped"] += 1
            elif not d["ok"]:
                st[g]["not a ball"] += 1
            elif d["box"][:2] == it["box"][:2]:
                st[g]["ring on a real ball"] += 1
            else:
                st[g]["ball elsewhere, ring off"] += 1
    for g in sorted(st):
        print(g, dict(st[g]))


if __name__ == "__main__":
    score() if "--score" in sys.argv else make(sys.argv[1] if len(sys.argv) > 1 else "m2")
