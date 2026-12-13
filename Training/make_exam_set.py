"""Exam frames for the final day / evening / night check (Success_Criteria.md).

Picks N frames spread evenly over each exam match (Training/exam_videos/), saves them at 1920x1080 for Rudra to
answer in the review page with no suggested box (so the answer key isn't steered by any model):
    .venv\\Scripts\\python.exe Training\\review_labels.py --exam     then open http://localhost:8791
Click the ball in play (or any moving ball over the court, same rule as training), N = no ball.
Output: Training/exam_labels/<vid>/review/{images,review.json}; answers land in review/decisions.json.
Usage: python Training/make_exam_set.py [--n 200]
"""
import glob, json, os, sys

import cv2

OUT = "Training/exam_labels"
W, H = 1920, 1080


def main():
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 200
    for video in sorted(glob.glob("Training/exam_videos/*.mp4")):
        vid = os.path.basename(video).split("__")[0]
        root = f"{OUT}/{vid}/review"
        if os.path.exists(f"{root}/review.json"):
            print(f"{vid}: already made, skipped"); continue
        os.makedirs(f"{root}/images", exist_ok=True)
        cap = cv2.VideoCapture(video)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        items = []
        for i in range(n):
            fn = int(total * (i + 0.5) / n)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
            ok, fr = cap.read()
            if not ok:
                continue
            if fr.shape[1] != W:
                fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA if fr.shape[1] > W else cv2.INTER_CUBIC)
            name = f"{vid}_f{fn:06d}"
            cv2.imwrite(f"{root}/images/{name}.jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            items.append({"name": name, "box": None, "side": "?", "model_found": None, "fill": False})
        json.dump(items, open(f"{root}/review.json", "w"), indent=0)
        print(f"{vid}: {len(items)} frames")


if __name__ == "__main__":
    main()
