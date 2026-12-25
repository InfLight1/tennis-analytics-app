"""Training set with simulated fast balls. The labeled pictures hold about 110 balls longer than 20 px among 27,000, so the
model misses fast balls on the camera's side, just where a rally's last shot lands. Here a ball is thrown through the 3D
court of a training video (gravity, air drag, one bounce), projected, blurred over the camera's shutter time and drawn into
the three moments of a labeled motion picture (motion_frames.py). The label is exact by construction.

Pictures are cut to 1280 px wide at full size, the scale the app uses, so nothing is shrunk in training.
Only training videos are used; exam and tuning matches never are (video_splits.audit).

More pictures come from the training videos themselves (--pictures): the balls today's model is sure of are the labels, and
anything it is unsure of is painted over, so it teaches nothing wrong.

Usage: python Training/build_dataset_streaks.py --pictures <weights.pt>    once: Training/datasets/ball_s1_pictures/
       python Training/build_dataset_streaks.py [--copies 2]
       -> Training/datasets/ball_s1/{train,valid}/{images,labels} + data.yaml
"""
import argparse, glob, os, pickle, shutil, sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "Code"), str(ROOT / "Training")]
import config  # noqa: E402
from ball_flight import G, K_DRAG, NET_X, R_BALL  # noqa: E402
from court_camera import net_height  # noqa: E402

SRC, OUT = ROOT / "Training/datasets/ball_m1", ROOT / "Training/datasets/ball_s1"
CAMERAS = ROOT / "Training/auto_label_cache/cameras.pkl"      # {training video id: its court_camera camera, 4K pixels}
W, H, CROP = 1920, 1080, 1280
PICTURES, SURE, NIGHT = ROOT / "Training/datasets/ball_s1_pictures", 0.5, "mqlqrA7Vk7Q"
STEP = 1 / 30                 # s between the three moments
BALL_CM = 3.35


def throw(rng):
    """One shot as positions (N, 3) in court cm every 1/600 s, from the hit to a while after its bounce."""
    to_near = rng.random() < 0.72
    serve = rng.random() < 0.15
    start = np.array([rng.uniform(1300, 2700), rng.uniform(-150, 970), 270 if serve else rng.uniform(20, 220)])
    land = np.array([rng.uniform(-200, 1150), rng.uniform(-200, 1020), R_BALL])
    if not to_near:
        start[0], land[0] = 2377 - start[0], 2377 - land[0]
    gap = land[:2] - start[:2]
    speed = rng.uniform(2800, 5200) if serve else np.exp(rng.uniform(np.log(900), np.log(3800)))
    t = np.linalg.norm(gap) / speed
    v = np.r_[gap / t, (land[2] - start[2] + 0.5 * G * t * t) / t]
    v[:2] *= 1 + 0.5 * K_DRAG * np.linalg.norm(gap)           # the air slows it down on the way
    p, path, dt = start.copy(), [], 1 / 600
    bounced = 0
    for _ in range(int(2.6 / dt)):
        path.append(p.copy())
        a = -K_DRAG * np.linalg.norm(v) * v
        a[2] -= G
        v = v + a * dt
        p = p + v * dt
        if p[2] < R_BALL and v[2] < 0:
            if bounced:
                break
            bounced = 1
            p[2] = R_BALL
            v = v * np.array([0.66, 0.66, -rng.uniform(0.62, 0.8)])
    path = np.array(path)
    k = np.argmax((path[:-1, 0] - NET_X) * (path[1:, 0] - NET_X) < 0)
    return path if k == 0 or path[k, 2] > net_height(path[k, 1]) else None


def smear(cam, path, i, shutter, soft, box):
    """How much of each pixel the ball covers (0-1) while the shutter is open from step i; box = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    n = max(2 * max(x1 - x0, y1 - y0), 4)
    at = np.clip(i + np.linspace(0, shutter * 600, n), 0, len(path) - 1)
    lo = np.minimum(at.astype(int), len(path) - 2)
    p = path[lo] + (path[lo + 1] - path[lo]) * (at - lo)[:, None]
    uv, depth = cam.project(p)
    uv, r = uv / 2, BALL_CM * cam.f / 2 / np.maximum(depth, 50)
    big = 4
    cover = np.zeros(((y1 - y0) * big, (x1 - x0) * big), np.float32)
    one = np.zeros_like(cover)
    for (u, w), rad in zip(uv, r):
        one[:] = 0
        cv2.circle(one, (int(round((u - x0) * big * 16)), int(round((w - y0) * big * 16))), int(round(rad * big * 16)), 1.0, -1,
                   cv2.LINE_8, 4)
        cover += one
    cover = cv2.resize(cover / n, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cover, (0, 0), soft)


def add_ball(img, cam, rng, shutter):
    """Draws one simulated ball into a motion picture (changed in place). -> its box in the middle moment, or None (nothing drawn)."""
    path = throw(rng)
    if path is None:
        return None
    step = int(STEP * 600)
    if len(path) < 2 * step + 30:
        return None
    uv, depth = cam.project(path)
    uv = uv / 2
    mid = np.arange(step, len(path) - step)
    inside = (uv[mid, 0] > 4) & (uv[mid, 0] < W - 4) & (uv[mid, 1] > 4) & (uv[mid, 1] < H - 4) & (depth[mid] > 120)
    if not inside.any():
        return None
    pace = np.linalg.norm(uv[mid + step] - uv[mid], axis=1) * inside
    i = int(rng.choice(mid, p=(pace ** 1.5 + 3 * inside) / (pace ** 1.5 + 3 * inside).sum()))       # fast moments more often
    light = rng.uniform(120, 255)
    soft = rng.uniform(0.5, 1.0)
    out, drawn = None, []
    for channel, k in enumerate((i - step, i, i + step)):
        ends = uv[[k, min(k + int(shutter * 600) + 1, len(uv) - 1)]]
        rad = BALL_CM * cam.f / 2 / max(depth[k], 50) + 5
        x0, y0 = np.floor(ends.min(0) - rad).astype(int)
        x1, y1 = np.ceil(ends.max(0) + rad).astype(int)
        if x1 - x0 > 400 or y1 - y0 > 400 or x1 <= 2 or y1 <= 2 or x0 >= W - 2 or y0 >= H - 2:
            if channel == 1:
                return None
            continue
        cover = smear(cam, path, k, shutter, soft, (x0, y0, x1, y1))
        a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        cover = cover[b0 - y0:b1 - y0, a0 - x0:a1 - x0]
        under = img[b0:b1, a0:a1, channel].astype(np.float32)
        if channel == 1:
            on = cover > max(0.35 * cover.max(), 0.08)
            if not on.any() or abs(light - under[on].mean()) * cover[on].mean() < 18:
                return None                                  # nobody could see it
            ys, xs = np.nonzero(on)
            out = [a0 + xs.min() - 0.5, b0 + ys.min() - 0.5, a0 + xs.max() + 1.5, b0 + ys.max() + 1.5]
        drawn.append(((slice(b0, b1), slice(a0, a1), channel), np.clip(under + (light - under) * np.minimum(cover, 1), 0, 255)))
    for where, pixels in drawn:
        img[where] = pixels
    return out


def read_labels(path):
    rows = []
    for line in open(path).read().splitlines():
        q = [float(v) for v in line.split()[1:]]
        if len(q) > 4:                                       # a polygon
            q = [(min(q[::2]) + max(q[::2])) / 2, (min(q[1::2]) + max(q[1::2])) / 2, max(q[::2]) - min(q[::2]), max(q[1::2]) - min(q[1::2])]
        if q:
            x, y, w, h = q[0] * W, q[1] * H, q[2] * W, q[3] * H
            rows.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    return rows


CAMS = []


def _init():
    CAMS[:] = pickle.load(open(CAMERAS, "rb")).values()
    cv2.setNumThreads(1)


def make(job):
    src, split, copy, seed = job
    rng = np.random.default_rng(seed)
    img = cv2.imread(str(src))
    if img is None or img.shape[:2] != (H, W):
        return 0, 0
    boxes = read_labels(str(src).replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)[:-4] + ".txt")
    shutter = np.exp(rng.uniform(np.log(1 / 1000), np.log(1 / 50)))
    new = []
    if rng.random() > 0.12:
        cam = CAMS[rng.integers(len(CAMS))]
        for _ in range(rng.integers(1, 4)):
            for _ in range(8):
                b = add_ball(img, cam, rng, shutter)
                if b:
                    new.append(b)
                    break
    if new and rng.random() < 0.8:
        b = new[rng.integers(len(new))]
        x0 = int(np.clip((b[0] + b[2]) / 2 - rng.uniform(60, CROP - 60), 0, W - CROP))
    else:
        x0 = int(rng.integers(0, W - CROP + 1))
    rows = []
    for a, b, c, d in boxes + new:
        a, c = np.clip([a - x0, c - x0], 0, CROP)
        b, d = np.clip([b, d], 0, H)
        if c - a >= 3 and d - b >= 3:
            rows.append(f"0 {(a + c) / 2 / CROP:.6f} {(b + d) / 2 / H:.6f} {(c - a) / CROP:.6f} {(d - b) / H:.6f}")
    name = f"{Path(src).stem}_s{copy}"
    cv2.imwrite(str(OUT / split / "images" / f"{name}.jpg"), img[:, x0:x0 + CROP],
                [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(82, 96)), cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    (OUT / split / "labels" / f"{name}.txt").write_text("\n".join(rows))
    return len(boxes), len(new)


def _grab(job):
    """Motion pictures of one training video: ten in a row, a third of a second apart, at random moments (jumping is slow)."""
    import motion_frames
    video, vid, count = job
    cap = cv2.VideoCapture(video)
    total, k = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), motion_frames.step_of(cap.get(cv2.CAP_PROP_FPS))
    for start in sorted(np.random.default_rng(7).integers(300, total - 600, count // 10)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        for n in range(10):
            frames = [cap.read()[1] for _ in range(2 * k + 1)][::k]
            if any(x is None for x in frames):
                break
            frames = [cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA) if x.shape[1] != W else x for x in frames]
            cv2.imwrite(str(PICTURES / "images" / f"{vid}_f{start + 10 * k * n + k:06d}.jpg"), motion_frames.motion_image(*frames),
                        [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
            for _ in range(8 * k - 1):
                cap.grab()
    return vid


def add_pictures(weights):
    from ultralytics import YOLO
    from video_splits import training_video
    for d in ("images", "labels"):
        shutil.rmtree(PICTURES / d, ignore_errors=True)
        (PICTURES / d).mkdir(parents=True)
    jobs = []
    for vid in pickle.load(open(CAMERAS, "rb")):
        video = glob.glob(str(ROOT / "Training/online_videos" / f"{glob.escape(training_video(vid))}*.mp4"))[0]
        jobs += [(video, vid, 900 if vid == NIGHT else 250)]
    with Pool(6) as pool:
        for vid in pool.imap_unordered(_grab, jobs):
            print(vid, "done", flush=True)
    model = YOLO(weights)
    for p in sorted((PICTURES / "images").glob("*.jpg")):
        img = cv2.imread(str(p))
        r = model(img, conf=0.05, imgsz=1920, verbose=False)[0]
        boxes, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        hide = np.zeros((H, W), np.uint8)
        for b in boxes[conf < SURE]:
            hide[max(int(b[1]) - 3, 0):int(b[3]) + 4, max(int(b[0]) - 3, 0):int(b[2]) + 4] = 255
        for b in boxes[conf >= SURE]:
            hide[max(int(b[1]) - 2, 0):int(b[3]) + 3, max(int(b[0]) - 2, 0):int(b[2]) + 3] = 0
        if hide.any():
            cv2.imwrite(str(p), cv2.inpaint(img, hide, 5, cv2.INPAINT_TELEA),
                        [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        (PICTURES / "labels" / f"{p.stem}.txt").write_text("\n".join(
            f"0 {(a + c) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b) / H:.6f}" for a, b, c, d in boxes[conf >= SURE]))


def held_out(paths, every=12):
    """Which of the _grab pictures are for validation: whole runs of ten, as the pictures of one run look alike."""
    out, run, last = [], -1, ("", 0)
    for p in paths:
        vid, frame = Path(p).stem.rsplit("_f", 1)
        run += vid != last[0] or int(frame) - last[1] > 40
        last = vid, int(frame)
        out.append(run % every == 0)
    return out


def main():
    from video_splits import audit
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--pictures", metavar="WEIGHTS")
    a = ap.parse_args()
    if a.pictures:
        return add_pictures(a.pictures)
    jobs = []
    for split in ("train", "valid"):
        for d in ("images", "labels"):
            shutil.rmtree(OUT / split / d, ignore_errors=True)
            (OUT / split / d).mkdir(parents=True)
        src = sorted(glob.glob(str(SRC / split / "images" / "*.jpg")))
        more = sorted(glob.glob(str(PICTURES / "images" / "*.jpg")))
        src += [p for p, held in zip(more, held_out(more)) if held == (split == "valid")]
        jobs += [(p, split, c, len(jobs) + 100000 * c + i) for c in range(a.copies if split == "train" else 1) for i, p in enumerate(src)]
    with Pool(10, initializer=_init) as pool:
        done = list(pool.imap_unordered(make, jobs, chunksize=16))
    print(len(done), "pictures,", sum(d[0] for d in done), "labeled and", sum(d[1] for d in done), "simulated balls")
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: train/images\nval: valid/images\nnc: 1\nnames: ['tennis-ball']\n")
    audit(OUT)


if __name__ == "__main__":
    main()
