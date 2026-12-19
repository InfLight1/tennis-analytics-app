"""Motion training set m1: the same labeled frames as v5, but each picture holds three moments in grey
(blue = a moment before, green = the frame itself, red = a moment after; ~1/30 s apart). A moving ball shows
as a coloured streak; lights, posts and balls lying still stay grey, so the model can tell them apart.

Each frame is re-read from its source video and checked against the labeled picture (frames that don't match
are dropped). Far-court close-ups are left out (the zoom pass can be added later). Test and exam videos are never
included. Empty-court clips (Training/empty_courts, CC BY stock footage, no ball anywhere) add no-ball pictures so
the model learns that fence ties, court specks and lines are not balls (Dec 15: the set had only 9 no-ball pictures).

Extra balls Rudra confirmed in the every-ball check (make_extra_review.py, Dec 16) are added to the labels: the
auto-labeled pictures carried one ball each, so other moving balls in them were taught as "not a ball".

Usage: python Training/build_dataset_m1.py [--limit N]  -> Training/datasets/ball_m1/{train,valid}/{images,labels} + data.yaml
       python Training/build_dataset_m1.py --labels-only   rewrite the labels only (after the every-ball check), pictures kept
"""
import collections, glob, os, re, sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Code"))
import auto_label as al  # noqa: E402
from motion_frames import motion_image, step_of  # noqa: E402

SRC = "Training/datasets/ball_v5"
OUT = "Training/datasets/ball_m1"
from video_splits import RESERVED as SKIP, audit
EMPTY_DIR = "Training/empty_courts"
EMPTY_EVERY_S = {"8Uq-83eF6M0": 1.0, "9Qo2PoOCU6A": 1.0, "zWQs7kTKcEY": 3.0}   # zWQs is one still shot: fewer samples
JPG = [cv2.IMWRITE_JPEG_QUALITY, 94, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]


def source_of(name):
    """(video path, frame number, video id or None) for a labeled picture, None if it can't be traced."""
    if name.startswith("far_"):
        return None
    m = re.match(r"(?:sure_near|sure|reviewed)_r\d+_(.{11})_f(\d{6})", name)
    if m:
        vid = m.group(1)
        if vid in SKIP:
            return None
        v = glob.glob(f"Training/online_videos/{vid}*.mp4")
        return (v[0], int(m.group(2)), vid) if v else None
    m = re.match(r"tennis1_clip2_f(\d{6})", name)
    if m:
        return ("Videos/tennis1_clip2.mp4", int(m.group(1)), None)
    m = re.match(r"frame_(\d{4})_jpg", name)
    if m:
        return ("Videos/Tennis1.mp4", int(m.group(1)) * 15, None)   # extractframes.py kept every 15th frame
    return None


def small(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA).astype(float)


def work(job):
    video, items = job
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    k = step_of(fps)
    done = []
    for fn, split, imgs in sorted(items):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fn - k))
        frs = []
        for _ in range(2 * k + 1):
            ok, fr = cap.read()
            if not ok:
                break
            frs.append(fr)
        if len(frs) < 2 * k + 1 or fn < k:
            continue
        vid = items_vid.get(video)
        frs = [cv2.resize(f, (al.W, al.H), interpolation=cv2.INTER_AREA) if f.shape[1] != al.W else f for f in frs]
        if vid:
            frs = [al.mask_frame(f, vid) for f in frs]
        ref = cv2.imread(imgs[0])
        if ref is None or abs(small(ref) - small(frs[k])).mean() > 12:   # not the labeled frame
            continue
        img = motion_image(frs[0], frs[k], frs[2 * k])
        for src in imgs:   # v5 repeats scarce frames: keep the repeats (same balance)
            base = os.path.basename(src).rsplit(".", 1)[0]
            cv2.imwrite(f"{OUT}/{split}/images/{base}.jpg", img, JPG)
            open(f"{OUT}/{split}/labels/{base}.txt", "w").write(label_text(split, base))
        done.append(fn)
    return video, len(items), len(done)


def add_empty(vid, every_s):
    """No-ball motion pictures from one empty-court clip; every 10th goes to valid."""
    cap = cv2.VideoCapture(f"{EMPTY_DIR}/{vid}.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    k, n = step_of(fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    made = 0
    for i, fn in enumerate(range(k, n - k, max(1, int(round(every_s * fps))))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn - k)
        frs = []
        for _ in range(2 * k + 1):
            ok, fr = cap.read()
            if not ok:
                break
            frs.append(cv2.resize(fr, (al.W, al.H), interpolation=cv2.INTER_AREA))
        if len(frs) < 2 * k + 1:
            continue
        split = "valid" if i % 10 == 9 else "train"
        base = f"empty_{vid}_f{fn:06d}"
        cv2.imwrite(f"{OUT}/{split}/images/{base}.jpg", motion_image(frs[0], frs[k], frs[2 * k]), JPG)
        open(f"{OUT}/{split}/labels/{base}.txt", "w").close()
        made += 1
    return made


items_vid = {}


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for split in ("train", "valid"):
        os.makedirs(f"{OUT}/{split}/images", exist_ok=True)
        os.makedirs(f"{OUT}/{split}/labels", exist_ok=True)
        for p in sorted(glob.glob(f"{SRC}/{split}/images/*.jpg")):
            s = source_of(os.path.basename(p))
            if not s:
                continue
            video, fn, vid = s
            items_vid[video] = vid
            groups[video][(fn, split)].append(p)
    jobs = [(v, [(fn, sp, imgs) for (fn, sp), imgs in g.items()][:limit]) for v, g in groups.items()]
    with Pool(min(8, len(jobs)), initializer=_init, initargs=(dict(items_vid),)) as pool:
        for video, n, ok in pool.imap_unordered(work, jobs):
            print(f"{os.path.basename(video)[:30]:30} {ok}/{n} frames", flush=True)
    for vid, every_s in EMPTY_EVERY_S.items():
        print(f"empty court {vid}: {add_empty(vid, every_s)} no-ball pictures", flush=True)
    with open(f"{OUT}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(OUT)}\ntrain: train/images\nval: valid/images\nnc: 1\nnames: ['tennis-ball']\n")
    for split in ("train", "valid"):
        lbls = glob.glob(f"{OUT}/{split}/labels/*.txt")
        print(split, len(os.listdir(f"{OUT}/{split}/images")), "pictures,",
              sum(os.path.getsize(x) > 0 for x in lbls), "with a ball")
    if not any(os.path.getsize(x) > 0 for x in glob.glob(f"{OUT}/train/labels/*.txt")):
        raise SystemExit("every label is empty: the label copy is broken")


def label_text(split, base):
    lbl = f"{SRC}/{split}/labels/{base}.txt"
    text = open(lbl).read() if os.path.exists(lbl) else ""
    for cx, cy, w, h in EXTRA.get((split, base), []):
        w, h = max(w, 8.0), max(h, 8.0)
        text = (text.rstrip("\n") + "\n" if text.strip() else "") + f"0 {cx / al.W:.6f} {cy / al.H:.6f} {w / al.W:.6f} {h / al.H:.6f}\n"
    return text


def labels_only():
    n = 0
    for split in ("train", "valid"):
        for p in glob.glob(f"{OUT}/{split}/labels/*.txt"):
            base = os.path.basename(p)[:-4]
            if base.startswith("empty_"):
                continue
            new = label_text(split, base)
            if open(p).read() != new:
                open(p, "w").write(new)
                n += 1
    print(f"{n} label files changed ({sum(len(v) for v in EXTRA.values())} extra balls on {len(EXTRA)} pictures)")
    for cache in glob.glob(f"{OUT}/*/labels.cache"):
        os.remove(cache)   # YOLO would keep reading the old labels


def _init(m):
    items_vid.update(m)


from make_extra_review import approved  # noqa: E402
EXTRA = approved()

if __name__ == "__main__":
    audit(SRC)
    if "--labels-only" in sys.argv:
        audit(OUT)
    labels_only() if "--labels-only" in sys.argv else main()
