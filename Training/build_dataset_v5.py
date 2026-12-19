"""Training set v5 = old hand-labeled San Ramon data (Roboflow v5 train/valid) + auto-labels from online matches
(sure/ and sure_near/ after a passing spot check, reviewed/ = human approvals) + far-court
close-ups cut from those auto frames. Test videos are never included.

Balanced (Rudra, Dec 13): day / evening / night within LIGHT_RATIO of each other, near and far balls within
SIDE_RATIO of each other inside each light, close-ups at most CROP_SHARE of the far frames kept. A scarce group is
repeated (up to MAX_REPEAT times; training flips and recolours each copy) before a big group is cut, so good
frames aren't thrown away. Frames a person said yes to are kept first when something has to be cut. The old San Ramon set (day, hand-labeled) is kept whole.

Usage: python Training/build_dataset_v5.py [--dry]   -> Training/datasets/ball_v5/{train,valid}/{images,labels} + data.yaml
About 1 in 10 auto-labeled frames goes to valid (spread over every video) so early stopping also sees new courts.
v4 (no sure_near, no close-ups) gained far balls but lost near ones: 15 vs 19 of 27 day near balls.
"""
import collections, glob, json, os, random, shutil, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import auto_label as al  # noqa: E402

OLD = "Training/roboflow_exports/v5"
AUTO = "Training/auto_labels"
OUT = "Training/datasets/ball_v5"
LIGHT_RATIO = 2.0      # biggest light group at most 2x the smallest
SIDE_RATIO = 1.25      # inside a light group, the bigger side at most 1.25x the smaller
MAX_REPEAT = 3
CROP_SHARE = 0.5       # far-court close-ups: at most half the far frames kept (a quarter of them with no ball)
DAY = {"hjDXclS8FCo", "oKb5BrB7vNg", "lUI09mQGEdA", "-U3hxOdgGVk", "5lNqTW9qFqs"}
EVENING = {"XD7pOGqj5AI"}
NIGHT = {"mqlqrA7Vk7Q", "FHKh3CLIxMA"}
DUSK = {"uyj3iAuMBCU", "s-hWMPjn2mc"}   # starts in low sun, ends under lights: split by how bright the sky is
from video_splits import RESERVED as TEST, check_names, training_video
from label_quality import status, rejected_frames
from pathlib import Path


def label_of(img):
    img = os.path.normpath(img)
    return os.path.join(os.path.dirname(os.path.dirname(img)), "labels", os.path.basename(img).rsplit(".", 1)[0] + ".txt")


def copy(img, split, name):
    shutil.copy(img, f"{OUT}/{split}/images/{name}")
    dst = f"{OUT}/{split}/labels/{name.rsplit('.', 1)[0]}.txt"
    if os.path.exists(label_of(img)):
        shutil.copy(label_of(img), dst)
    else:
        open(dst, "w").close()   # no-ball frame


def light_of(vid, img):
    if vid in DAY:
        return "day"
    if vid in EVENING:
        return "evening"
    if vid in NIGHT:
        return "night"
    if vid in DUSK:
        return "evening" if cv2.imread(img, 0)[:360].mean() > 120 else "night"
    raise ValueError(f"{vid}: add it to DAY / EVENING / NIGHT")


def side_of(img, H):
    cx, cy = [float(v) for v in open(label_of(img)).read().split()[1:3]]
    return al_half(H, cx * al.W, cy * al.H)


def al_half(H, x, y):
    p = np.linalg.inv(np.asarray(H)) @ np.array([x, y, 1.0])
    return "far" if p[2] <= 0 or p[0] / p[2] > 1188.5 else "near"


def far_crop(img_path, H, split, name, keep_empty):
    """Far court, cut out at full 1920x1080 detail (training scales it up to 1280: the ball is ~2x the size it is
    in a whole frame). Returns 'ball', 'empty' or None (skipped)."""
    x0, y0, x1, y1 = al.far_box(H, al.W, al.H, 1)
    rows = []
    for line in open(label_of(img_path)).read().split("\n"):
        if line.strip():
            c, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx) * al.W, float(cy) * al.H, float(w) * al.W, float(h) * al.H
            if x0 <= cx < x1 and y0 <= cy < y1:
                rows.append(f"0 {(cx - x0) / (x1 - x0):.6f} {(cy - y0) / (y1 - y0):.6f} {w / (x1 - x0):.6f} {h / (y1 - y0):.6f}")
    if not rows and not keep_empty:
        return None
    img = cv2.imread(img_path)
    cv2.imwrite(f"{OUT}/{split}/images/{name}.jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    open(f"{OUT}/{split}/labels/{name}.txt", "w").write("\n".join(rows) + ("\n" if rows else ""))
    return "ball" if rows else "empty"


def take(frames, n):
    """n frames: cut (person-checked ones kept first) or repeated (at most MAX_REPEAT copies of each)."""
    random.shuffle(frames)
    frames.sort(key=lambda f: f["src"] != "reviewed")
    if n <= len(frames):
        return frames[:n]
    n = min(n, MAX_REPEAT * len(frames))
    return [dict(f, rep=i // len(frames)) for i, f in enumerate(frames * MAX_REPEAT)][:n]


def targets(uniq):
    """uniq[(light, side)] = unique frames -> how many to use of each (repeats allowed up to MAX_REPEAT)."""
    t = {}
    for l in ("day", "evening", "night"):
        n, f = uniq[(l, "near")], uniq[(l, "far")]
        small, big = min(n, f), max(n, f)
        s_ = min(MAX_REPEAT * small, max(small, big / SIDE_RATIO))
        b_ = min(big, SIDE_RATIO * s_)
        t[(l, "near")], t[(l, "far")] = (s_, b_) if n <= f else (b_, s_)
    tot = lambda l: t[(l, "near")] + t[(l, "far")]
    top = max(tot(l) for l in ("day", "evening", "night"))
    for l in ("day", "evening", "night"):          # grow small lights
        if tot(l) and tot(l) * LIGHT_RATIO < top:
            k = top / LIGHT_RATIO / tot(l)
            k = min([k] + [MAX_REPEAT * uniq[(l, sd)] / t[(l, sd)] for sd in ("near", "far") if t[(l, sd)]])
            for sd in ("near", "far"):
                t[(l, sd)] *= k
    low = min(tot(l) for l in ("day", "evening", "night"))
    for l in ("day", "evening", "night"):          # then cut big ones
        if tot(l) > LIGHT_RATIO * low:
            k = LIGHT_RATIO * low / tot(l)
            for sd in ("near", "far"):
                t[(l, sd)] *= k
    return {g: int(v) for g, v in t.items()}


def main():
    dry = "--dry" in sys.argv
    random.seed(0)
    courts = json.load(open(os.path.join(al.CACHE, "courts.json")))
    frames = []
    for vid_dir in sorted(glob.glob(f"{AUTO}/*/")):
        vid = os.path.basename(os.path.normpath(vid_dir))
        if vid.startswith("_") or vid in TEST:
            continue
        training_video(vid)
        if any((Path(vid_dir) / pool).exists() for pool in ("sure", "sure_near")):
            state, reason = status(Path(vid_dir))
            print(vid, state, reason)
            if state == "fail":
                continue
            if state != "pass" and not dry:
                raise ValueError(f"{vid}: training check {state}. {reason}")
        H = courts[vid]["H"]
        rejected = rejected_frames(vid)
        for src in ("sure", "reviewed", "sure_near"):
            for img in glob.glob(f"{vid_dir}{src}/images/*.jpg"):
                if Path(img).stem in rejected:
                    continue
                frames.append({"img": img, "vid": vid, "src": src, "H": H, "light": light_of(vid, img), "side": side_of(img, H)})
    check_names(f["img"] for f in frames)
    for split in ("train", "valid"):
        check_names(glob.glob(f"{OLD}/{split}/images/*.jpg"))
    groups = collections.defaultdict(list)
    for f in frames:
        groups[(f["light"], f["side"])].append(f)
    want = targets({g: len(v) for g, v in groups.items()} | {(l, sd): len(groups[(l, sd)]) for l in ("day", "evening", "night") for sd in ("near", "far")})
    for g, n in want.items():
        groups[g] = take(groups[g], n)
    crops = {}
    for l in ("day", "evening", "night"):
        far = groups[(l, "far")]
        crops[l] = far[:int(CROP_SHARE * len(far))]
    print(f"{'light':8} {'near':>6} {'far':>6} {'close-ups':>10}   (unique frames before: near / far)")
    for l in ("day", "evening", "night"):
        before = collections.Counter(f["side"] for f in frames if f["light"] == l)
        print(f"{l:8} {len(groups[(l, 'near')]):6} {len(groups[(l, 'far')]):6} {len(crops[l]):10}   ({before['near']} / {before['far']})")
    n_old = {s: len(glob.glob(f"{OLD}/{s}/images/*.jpg")) for s in ("train", "valid")}
    print(f"old San Ramon set (day, hand-labeled, kept whole): {n_old}")
    if dry:
        print("Preview only. Includes unchecked pools, excludes failed videos.")
        return
    if not frames:
        raise ValueError("No approved frames available. Keeping existing dataset.")
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for s in ("train", "valid"):
        os.makedirs(f"{OUT}/{s}/images"); os.makedirs(f"{OUT}/{s}/labels")
    for split in ("train", "valid"):
        for img in glob.glob(f"{OLD}/{split}/images/*.jpg"):
            assert not os.path.basename(img).startswith(TEST)
            copy(img, split, os.path.basename(img))
    split_of = {}
    for g in groups.values():
        for f in g:
            if f["img"] not in split_of:
                split_of[f["img"]] = "valid" if random.random() < 0.1 else "train"
            if f.get("rep") and split_of[f["img"]] == "valid":
                continue     # copies only help training; valid keeps one of each
            copy(f["img"], split_of[f["img"]], f"{f['src']}_r{f.get('rep', 0)}_" + os.path.basename(f["img"]))
    for l, fs in crops.items():
        for f in fs:
            far_crop(f["img"], f["H"], split_of[f["img"]], f"far_r{f.get('rep', 0)}_" + os.path.basename(f["img"]).rsplit(".", 1)[0],
                     keep_empty=random.random() < 0.25)
    with open(f"{OUT}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(OUT)}\ntrain: train/images\nval: valid/images\nnc: 1\nnames: ['Tennis-Ball']\n")
    for split in ("train", "valid"):   # guard: a path slip once left every label empty
        files = glob.glob(f"{OUT}/{split}/labels/*.txt")
        boxed = sum(1 for f in files if os.path.getsize(f) > 0)
        print(f"{split}: {boxed} of {len(files)} pictures have a ball box")
        assert boxed > 0.5 * len(files), "labels missing: check the label paths"
    assert not [f for f in glob.glob(f"{OUT}/*/images/*") if any(t in f for t in TEST + ("t0JCK2q9aZU",))], "test or excluded frames got in"


if __name__ == "__main__":
    main()
