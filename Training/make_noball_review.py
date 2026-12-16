"""Frames from the training matches where the motion model puts a box, for Rudra's check: is it a ball?
Most are moments with no ball in play (the wrong boxes the model makes in real matches); his N answers become
no-ball training pictures, his clicks become extra ball labels. Test and exam videos are never used.

Usage: python Training/make_noball_review.py <motion model.pt> [per_video=20]
  -> Training/noball_review/<vid>/review/{images/,review.json}; check with `review_labels.py --noball`.
"""
import glob, json, os, random, sys

import cv2

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Code"))
import auto_label as al  # noqa: E402
from motion_frames import motion_image, step_of  # noqa: E402

ROOT = "Training/noball_review"
VIDS = ["-U3hxOdgGVk", "5lNqTW9qFqs", "FHKh3CLIxMA", "XD7pOGqj5AI", "hjDXclS8FCo", "lUI09mQGEdA",
        "mqlqrA7Vk7Q", "oKb5BrB7vNg", "s-hWMPjn2mc", "uyj3iAuMBCU"]   # training matches (hard courts) only
TRIES = 150


def frames_of(cap, fn, k):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fn - k)
    out = []
    for _ in range(2 * k + 1):
        ok, fr = cap.read()
        if not ok:
            return None
        if fr.shape[1] != al.W:
            fr = cv2.resize(fr, (al.W, al.H), interpolation=cv2.INTER_AREA)
        out.append(fr)
    return out


def main():
    from ultralytics import YOLO
    model, per_video = YOLO(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20
    for vid in VIDS:
        path = glob.glob(f"Training/online_videos/{vid}*.mp4")[0]
        cap = cv2.VideoCapture(path)
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        k = step_of(fps)
        rnd = random.Random(vid)
        picks = sorted(rnd.sample(range(int(fps * 30), n - int(fps * 30)), TRIES))
        found = []
        for fn in picks:
            frs = frames_of(cap, fn, k)
            if frs is None:
                continue
            frs = [al.mask_frame(f, vid) for f in frs]
            r = model.predict(motion_image(*frs[::k]), imgsz=1280, conf=0.25, verbose=False)[0]
            if len(r.boxes):
                x1, y1, x2, y2 = r.boxes.xyxy[0].tolist()   # top box = what the app would trust most
                found.append((fn, frs[k], [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]))
        rnd.shuffle(found)
        out = f"{ROOT}/{vid}/review"
        os.makedirs(f"{out}/images", exist_ok=True)
        items = []
        for fn, img, box in sorted(found[:per_video]):
            name = f"{vid}_f{fn:06d}"
            cv2.imwrite(f"{out}/images/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            items.append({"name": name, "box": [round(v, 1) for v in box], "side": "nb", "frame": fn})
        json.dump(items, open(f"{out}/review.json", "w"), indent=0)
        print(f"{vid}: {len(found)} of {TRIES} sampled frames have a box, {len(items)} kept", flush=True)


if __name__ == "__main__":
    main()
