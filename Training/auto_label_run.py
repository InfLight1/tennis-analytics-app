"""Auto-label a whole training video (labeling rule from Dec 12: every moving ball over our court).

Picks short clips spread over the video, finds ball candidates in every frame of each clip (ball model on the
whole frame, ball model on the far court zoomed in, motion blobs), then labels every few frames:
  sure   -> straight into training (Training/auto_labels/<vid>/sure/)
  review -> a person says yes/no in review_labels.py (Training/auto_labels/<vid>/review/)
Balanced: far-side and model-missed frames are kept; easy near-side frames are capped.

Usage: python Training/auto_label_run.py <video_id> [--clips 120]
       python Training/auto_label_run.py <video_id> --near-only --seed 1
         -> only sure near-side frames the model already finds, into <vid>/sure_near/ (no zoom pass, ~3x faster).
            v4 lost near-side balls because the balancing above left too few of them in.
Never run on the 3 test videos or exam matches (refuses).
"""
import argparse, glob, json, math, os, random, sys, time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import auto_label as al  # noqa: E402

OUT = "Training/auto_labels"
NEVER = {"YI9KjALM9q8", "JReOUveKesY", "VmAJb-1wqdE"}     # test set: never training data
EASY_PER_HARD = 1.0       # at most this many easy (near side, model already finds it) sure labels per hard one
PER_CLIP = {"sure": 4, "review": 2}   # frames in one clip look alike: spread picks over clips, not within one


def half_of(H, x, y):
    if H is None:
        return "unknown"
    p = np.linalg.inv(np.asarray(H)) @ np.array([x, y, 1.0])
    return "far" if p[2] <= 0 or p[0] / p[2] > 1188.5 else "near"


def detect_clip(cap, start, end, vid, H, model, fw, fh, zoom=True):
    """Candidates for frames start..end: {frame: {"y": full-frame model, "z": zoomed far court, "m": motion}},
    plus the 1920x1080 picture of every frame."""
    up = 2.0 if fw < 3000 else 1.0
    bx = al.far_box(H, fw, fh, up) if H is not None and zoom else None
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, greys, crops = {}, [], []
    for j in range(start, end + 1):
        ok, fr = cap.read()
        if not ok:
            break
        fr = al.mask_frame(fr, vid)
        small = fr if fw == al.W else cv2.resize(fr, (al.W, al.H), interpolation=cv2.INTER_AREA)
        frames[j] = small
        greys.append((j, cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)))
        if bx:
            x0, y0, x1, y1 = bx
            c = fr[y0:y1, x0:x1]
            crops.append((j, c if up == 1.0 else cv2.resize(c, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)))
    cand = {j: {"y": [], "z": [], "m": []} for j in frames}
    nums = list(frames)
    for i in range(0, len(nums), 16):
        part = nums[i:i + 16]
        for j, r in zip(part, model([frames[j] for j in part], conf=al.DET_CONF, imgsz=al.IMGSZ, verbose=False, half=True)):
            cand[j]["y"] = [[round(v, 1) for v in b] + [round(c, 3)] for b, c in
                            zip(r.boxes.xywh.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())]
    if crops:
        x0, y0, x1, y1 = bx
        sx = al.W / fw
        imgsz = int(min(3200, round(crops[0][1].shape[1] / 32) * 32))
        for i in range(0, len(crops), 8):
            part = crops[i:i + 8]
            for (j, c), r in zip(part, model([c for _, c in part], conf=al.DET_CONF, imgsz=imgsz, verbose=False, half=True)):
                cand[j]["z"] = [[round((x0 + cx / up) * sx, 1), round((y0 + cy / up) * sx, 1), round(bw / up * sx, 1),
                                 round(bh / up * sx, 1), round(cf, 3)]
                                for (cx, cy, bw, bh), cf in zip(r.boxes.xywh.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())]
    for i in range(1, len(greys) - 1):
        cand[greys[i][0]]["m"] = al.motion_blobs(greys[i - 1][1], greys[i][1], greys[i + 1][1])
    return cand, frames


def write(folder, name, img, box):
    os.makedirs(f"{folder}/images", exist_ok=True); os.makedirs(f"{folder}/labels", exist_ok=True)
    cv2.imwrite(f"{folder}/images/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cx, cy, w, h = box
    w, h = max(w, 8.0), max(h, 8.0)
    with open(f"{folder}/labels/{name}.txt", "w") as f:
        f.write(f"0 {cx / al.W:.6f} {cy / al.H:.6f} {w / al.W:.6f} {h / al.H:.6f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid"); ap.add_argument("--clips", type=int, default=120); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--near-only", action="store_true")
    a = ap.parse_args()
    if a.vid in NEVER:
        sys.exit(f"{a.vid} is a test video: never auto-label it for training")
    from ultralytics import YOLO
    model = YOLO(al.MODEL)
    video = glob.glob(f"Training/online_videos/{a.vid}*.mp4")[0]
    courts = json.load(open(os.path.join(al.CACHE, "courts.json")))
    c = courts.get(a.vid, {})
    H = c.get("H") if c.get("score", 0) >= 0.85 else None
    if H is None:
        sys.exit(f"{a.vid}: no court yet (mark its corners in courts.json first)")
    cap = cv2.VideoCapture(video)
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw, fh = int(cap.get(3)), int(cap.get(4))
    L, k, stride = round(fps * al.LONG_SEC), al.k_for(fps), max(1, round(fps / 10))
    random.seed(a.seed)
    centres = sorted(int(n * (i + random.random()) / a.clips) for i in range(a.clips))
    centres = [x for x in centres if 2 * L < x < n - 2 * L - 2]
    root = f"{OUT}/{a.vid}"
    found = []   # (kind, hard, name, img, box, info)
    t0 = time.time()
    for ci, cc in enumerate(centres):
        clip_found = []
        cand, frames = detect_clip(cap, cc - 2 * L - 1, cc + 2 * L + 1, a.vid, H, model, fw, fh, zoom=not a.near_only)
        for fn in range(cc - L, cc + L + 1, stride):
            dets = {str(j - fn): cand[j]["y"] for j in range(fn - L, fn + L + 1) if j in cand}
            extra = {str(j - fn): {"m": cand[j]["m"], **({"z": cand[j]["z"]} if abs(j - fn) <= k else {})}
                     for j in range(fn - L, fn + L + 1) if j in cand}
            r = al.label_frame(dets, extra, fps, H)
            if not r.get("box"):
                continue
            box = r["box"]
            hi = [d for d in cand[fn]["y"] if d[4] >= 0.3]
            model_found = any(math.hypot(d[0] - box[0], d[1] - box[1]) < 12 for d in hi)
            side = half_of(H, box[0], box[1])
            hard = side == "far" or not model_found
            sure = al.is_sure(r, fps)
            clip_found.append(("sure" if sure else "review", hard, f"{a.vid}_f{fn:06d}", frames[fn], box,
                          {"side": side, "model_found": model_found, "fill": bool(r.get("fill_sure")),
                           "travel": r.get("travel", 0)}))
        if a.near_only:
            got = [f for f in clip_found if f[0] == "sure" and not f[1]]
            found += [got[i * len(got) // 3] for i in range(3)] if len(got) > 3 else got
            if (ci + 1) % 10 == 0:
                print(f"  clip {ci + 1}/{len(centres)}: {len(found)} near balls so far, {time.time() - t0:.0f} s", flush=True)
            continue
        for kind in ("sure", "review"):
            got = [f for f in clip_found if f[0] == kind and (kind == "sure" or f[1])]
            hard_first = sorted(got, key=lambda f: not f[1])   # hard ones first
            pick = hard_first[:PER_CLIP[kind]] if len(got) <= PER_CLIP[kind] else \
                [hard_first[i * len(hard_first) // PER_CLIP[kind]] for i in range(PER_CLIP[kind])]
            found += pick
        if (ci + 1) % 10 == 0:
            print(f"  clip {ci + 1}/{len(centres)}: {len(found)} balls so far, {time.time() - t0:.0f} s", flush=True)
    if a.near_only:
        for f in found:
            write(f"{root}/sure_near", f[2], f[3], f[4])
        print(f"{a.vid}: {len(found)} near-side sure labels -> {root}/sure_near")
        return
    # balance: keep every hard frame; cap easy sure frames; easy unsure frames are not worth a person's time
    hard_n = sum(1 for f in found if f[1])
    easy = [f for f in found if not f[1] and f[0] == "sure"]
    random.shuffle(easy)
    keep_easy = {f[2] for f in easy[:int(EASY_PER_HARD * hard_n)]}
    review = []
    counts = {"sure hard": 0, "sure easy": 0, "review": 0}
    for kind, hard, name, img, box, info in found:
        if kind == "sure" and (hard or name in keep_easy):
            write(f"{root}/sure", name, img, box)
            counts["sure hard" if hard else "sure easy"] += 1
        elif kind == "review" and hard:
            write(f"{root}/review", name, img, box)
            review.append({"name": name, "box": box, **info})
            counts["review"] += 1
    os.makedirs(f"{root}/review", exist_ok=True)
    json.dump(review, open(f"{root}/review/review.json", "w"), indent=0)
    sides = {}
    for f in found:
        sides[f[5]["side"]] = sides.get(f[5]["side"], 0) + 1
    print(f"{a.vid}: {len(centres)} clips, {len(found)} balls found ({sides}); kept {counts}")
    json.dump({"clips": len(centres), "found": len(found), "sides": sides, **counts}, open(f"{root}/summary.json", "w"))


if __name__ == "__main__":
    main()
