"""Auto-label the ball in play: keep only a ball that moves along a smooth path over neighbouring frames.

Why: one still picture can't tell the ball in play from lights, posts, balls lying on court or balls on the
next court. The original video can: the ball in play moves smoothly frame to frame, the rest doesn't.

Stage 1, detect: the ball model looks at each target frame and K frames either side (low confidence, so
faint balls stay in). Candidates are cached per video in Training/auto_label_cache/<video_id>.json.
Stage 2, link: for each target frame, find the best moving path through the candidates. The frame is
labelled BALL (one box), EMPTY (no ball in play) or UNSURE (goes to a person).

Usage:
  python Training/auto_label.py detect <video.mp4> <frame numbers file or batch images folder>
  Whole videos: Training/auto_label_run.py; grading: Training/grade_v2.py + half_report.py
"""
import glob, json, math, os, re, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from mask_overlays import MASKS  # noqa: E402

MODEL = "Models/tennis_ball_v1.pt"
CACHE = "Training/auto_label_cache"
W, H = 1920, 1080          # every label frame is 1920x1080 (4K videos are scaled down)
H_ = H
DET_CONF = 0.05
IMGSZ = 1280               # same as make_label_batch.py / the app at 1080p

# linking settings, in 1920x1080 pixels per frame at 60 fps (scaled by fps)
V_MIN = 1.5                # slower than this = still ball, light, post, ball carried between points
V_MAX = 110.0              # faster serve than any real one
MIN_SUPPORT = 4            # frames on the path (of 2K+1) for a BALL label
SURE_EMPTY_CONF = 0.15     # EMPTY only if nothing at frame 0 is at least this sure
MAX_PER_FRAME = 12         # strongest candidates per frame kept for path matching (busy courts: shadows, leaves)
SIDE_MARGIN = 300          # cm beyond the doubles sidelines still counted as this court (next court is ~370+ away)
NEAR_MARGIN = 300          # cm behind the near baseline


def on_court(x, y, Hinv):
    """Could this image point be the ball over this court? Points are projected to the ground, so a ball in
    the air lands farther away than it is; the side margin grows with that distance to keep high balls."""
    if Hinv is None:
        return True
    p = Hinv @ np.array([x, y, 1.0])
    if p[2] <= 0:                     # above the horizon: a high ball
        return True
    cx, cy = p[0] / p[2], p[1] / p[2]
    if cx < -NEAR_MARGIN:
        return False
    m = SIDE_MARGIN + 0.25 * max(0.0, cx - 2377)
    return -137 - m <= cy <= 960 + m


def video_id(path):
    return os.path.basename(path)[:11]


def frame_no(name):
    m = re.search(r"_f(\d{6})", os.path.basename(name))
    return int(m.group(1)) if m else None


def k_for(fps):
    return max(3, round(fps / 15))


def mask_frame(img, vid):
    h, w = img.shape[:2]
    for x0, y0, x1, y1 in MASKS.get(vid, []):
        img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    return img


def detect(video, frames, model=None, out=None):
    """Cache ball candidates for each frame in `frames` and its K neighbours each side."""
    from ultralytics import YOLO
    model = model or YOLO(MODEL)
    vid = video_id(video)
    out = out or os.path.join(CACHE, f"{vid}.json")
    cache = json.load(open(out)) if os.path.exists(out) else {"fps": None, "frames": {}}
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cache["fps"], k = fps, k_for(fps)
    for fn in sorted(set(frames)):
        if str(fn) in cache["frames"]:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(fn - k, 0))
        imgs, nums = [], []
        for j in range(max(fn - k, 0), fn + k + 1):
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[1] != W:
                fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            imgs.append(mask_frame(fr, vid)); nums.append(j)
        res = model(imgs, conf=DET_CONF, imgsz=IMGSZ, verbose=False, half=True)
        cache["frames"][str(fn)] = {
            str(j - fn): [[round(v, 1) for v in b] + [round(c, 3)] for b, c in
                          zip(r.boxes.xywh.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())]
            for j, r in zip(nums, res)}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(cache, open(out, "w"))
    return cache


MOTION_CONF = 0.3          # score given to a motion blob (no model involved)


def far_box(H, frame_w, frame_h, scale):
    """Image box (in a frame of frame_w x frame_h) around the far half of the court, with room above for
    high balls. H is court -> 1920x1080 image."""
    pts = np.array([[x, y, 1.0] for x in (1188.5, 2377 + 600) for y in (-137 - 300, 960 + 300)]) @ np.asarray(H).T
    pts = pts[:, :2] / pts[:, 2:]
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    y0 -= 0.8 * (y1 - y0) + 40
    k = frame_w / W
    x0, x1 = max(int(x0 * k), 0), min(int(x1 * k), frame_w)
    y0, y1 = max(int(y0 * k), 0), min(int(y1 * k), frame_h)
    return x0, y0, x1, y1


def motion_blobs(prev, cur, nxt, max_n=40):
    """Small things that moved in both steps prev->cur->nxt (grey 1920x1080). Players make big blobs and are
    dropped; the ball is a small blob."""
    d = np.minimum(cv2.absdiff(cur, prev), cv2.absdiff(nxt, cur))
    m = (d > 14).astype(np.uint8)
    big = cv2.dilate(m, np.ones((15, 15), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(big)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w > 60 or h > 60:          # 15 px dilation included: a raw blob up to ~45 px
            continue
        sub = m[y:y + h, x:x + w]
        if sub.sum() < 2:
            continue
        ys, xs = np.nonzero(sub)
        wt = d[y:y + h, x:x + w][ys, xs].astype(float)
        out.append([round(float((xs * wt).sum() / wt.sum() + x), 1), round(float((ys * wt).sum() / wt.sum() + y), 1),
                    0, 0, MOTION_CONF, float(wt.sum())])
    out.sort(key=lambda b: -b[5])
    return [b[:5] for b in out[:max_n]]


def detect_extra(video, frames, H, model=None, short_k=None):
    """Model-free and zoomed candidates for every frame of the long window, cached in <vid>.extra.json:
    'm' = motion blobs (whole long window), 'z' = model on the far court zoomed (2x for 1080p, native for 4K;
    short window only, it is slow)."""
    from ultralytics import YOLO
    vid = video_id(video)
    out = os.path.join(CACHE, f"{vid}.extra.json")
    cache = json.load(open(out)) if os.path.exists(out) else {"fps": None, "frames": {}}
    todo = [fn for fn in sorted(set(frames)) if str(fn) not in cache["frames"]]
    if not todo:
        return cache
    model = model or YOLO(MODEL)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS); cache["fps"] = fps
    L, k = round(fps * LONG_SEC), short_k or k_for(fps)
    fw, fh = int(cap.get(3)), int(cap.get(4))
    up = 2.0 if fw < 3000 else 1.0                       # zoom: 1080p doubled, 4K used as is
    bx = far_box(H, fw, fh, up) if H is not None else None
    for fn in todo:
        start = max(fn - L - 1, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        greys, crops, nums = [], [], []
        for j in range(start, fn + L + 2):
            ok, fr = cap.read()
            if not ok:
                break
            fr = mask_frame(fr, vid)
            small = fr if fw == W else cv2.resize(fr, (W, H_), interpolation=cv2.INTER_AREA)
            greys.append(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0))
            if bx and abs(j - fn) <= k:
                x0, y0, x1, y1 = bx
                c = fr[y0:y1, x0:x1]
                if up != 1.0:
                    c = cv2.resize(c, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
                crops.append((j, c))
            nums.append(j)
        res = {}
        for i in range(1, len(greys) - 1):
            res.setdefault(str(nums[i] - fn), {})["m"] = motion_blobs(greys[i - 1], greys[i], greys[i + 1])
        if crops:
            x0, y0, x1, y1 = bx
            sx = W / fw
            imgsz = int(min(3200, round(max(c.shape[1] for _, c in crops) / 32) * 32))
            for i in range(0, len(crops), 8):
                part = crops[i:i + 8]
                for (j, c), r in zip(part, model([c for _, c in part], conf=DET_CONF, imgsz=imgsz, verbose=False, half=True)):
                    boxes = []
                    for (cx, cy, bw, bh), cf in zip(r.boxes.xywh.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()):
                        boxes.append([round((x0 + cx / up) * sx, 1), round((y0 + cy / up) * sx, 1),
                                      round(bw / up * sx, 1), round(bh / up * sx, 1), round(cf, 3)])
                    res.setdefault(str(j - fn), {})["z"] = boxes
        cache["frames"][str(fn)] = res
    json.dump(cache, open(out, "w"))
    return cache


def with_extra(dets, extra, use_motion=True, use_zoom=True, r=8):
    """Add zoomed-model and motion candidates to the normal ones (same spot = one candidate, best score)."""
    out = {t: [list(d) for d in ds] for t, ds in dets.items()}
    for t, e in extra.items():
        lst = out.setdefault(t, [])
        for src, on in (("z", use_zoom), ("m", use_motion)):
            if not on:
                continue
            for d in e.get(src, []):
                near = [x for x in lst if math.hypot(x[0] - d[0], x[1] - d[1]) <= r]
                if near:
                    x = max(near, key=lambda x: x[4])
                    if d[4] > x[4]:
                        x[4] = d[4]
                    if x[2] == 0 and d[2] > 0:
                        x[2], x[3] = d[2], d[3]
                    if src == "m":
                        x[4] = min(1.0, x[4] + 0.1)      # moved + looks like a ball
                else:
                    lst.append(list(d))
    return out


def is_sure(r, fps):
    """Baseline for extending paths. The ball sits on a smooth path through all but one frame of
    the short look, the model is fairly confident along it (average 0.5), and over the long look it travels
    at least 80 px. Use training_sure for the stricter training decision."""
    k = k_for(fps)
    return (r["state"] == "BALL" and r["support"] >= 2 * k and r["score"] >= 0.5 * 2 * k
            and r.get("travel", 0) >= 80)


def training_sure(r, fps):
    """Require direct model evidence in all but one sample and twice the travel.

    Motion blobs and gap fills can support a path without proving ball identity.
    Still requires a separate human check on each new training video.
    """
    return (bool(r.get("box")) and not r.get("fill_sure") and is_sure(r, fps)
            and r.get("model_pts", 0) >= 2 * k_for(fps) and r["travel"] >= 160)


LONG_SEC = 0.5             # long look either side, to see how far the ball travels


def detect_long(video, frames, model=None):
    """Like detect() but over +-LONG_SEC (every frame), cached in <video_id>.long.json."""
    from ultralytics import YOLO
    vid = video_id(video)
    out = os.path.join(CACHE, f"{vid}.long.json")
    cache = json.load(open(out)) if os.path.exists(out) else {"fps": None, "frames": {}}
    todo = [fn for fn in sorted(set(frames)) if str(fn) not in cache["frames"]]
    if not todo:
        return cache
    model = model or YOLO(MODEL)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS); cache["fps"] = fps
    L = round(fps * LONG_SEC)
    for fn in todo:
        start = max(fn - L, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        res = {}
        imgs, nums = [], []
        for j in range(start, fn + L + 1):
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[1] != W:
                fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            imgs.append(mask_frame(fr, vid)); nums.append(j)
        for i in range(0, len(imgs), 16):
            for j, r in zip(nums[i:i + 16], model(imgs[i:i + 16], conf=DET_CONF, imgsz=IMGSZ, verbose=False, half=True)):
                res[str(j - fn)] = [[round(v, 1) for v in b] + [round(c, 3)] for b, c in
                                    zip(r.boxes.xywh.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())]
        cache["frames"][str(fn)] = res
    json.dump(cache, open(out, "w"))
    return cache


def travel(seed, dets, fps, H=None, max_gap=3):
    """Follow the ball from `seed` ({offset: det}, the short path) out to the whole long window, one frame at a
    time, predicting from the last points. Returns (frames on the path, how far it travelled in px, path)."""
    if H is not None:
        Hinv = np.linalg.inv(np.asarray(H))
        dets = {t: [d for d in ds if on_court(d[0], d[1], Hinv)] for t, ds in dets.items()}
    by_t = {int(t): ds for t, ds in dets.items() if ds}
    lo, hi = min(map(int, dets)), max(map(int, dets))
    path = dict(seed)
    for step in (1, -1):
        gap = 0
        t = max(path) if step > 0 else min(path)
        while lo <= t + step <= hi and gap <= max_gap:
            t += step
            last = sorted(path, reverse=step > 0)[:3]
            if len(last) >= 2:
                a, b = last[1], last[0]
                vx, vy = (path[b][0] - path[a][0]) / (b - a), (path[b][1] - path[a][1]) / (b - a)
            else:
                vx = vy = 0.0
            ref = last[0]
            px, py = path[ref][0] + vx * (t - ref), path[ref][1] + vy * (t - ref)
            tol = 8 + 0.5 * math.hypot(vx, vy) * (gap + 1)
            ds = by_t.get(t, [])
            d = min(ds, key=lambda d: (d[0] - px) ** 2 + (d[1] - py) ** 2) if ds else None
            if d is not None and math.hypot(d[0] - px, d[1] - py) <= tol:
                path[t] = d; gap = 0
            else:
                gap += 1
    xs = np.array([path[t][:2] for t in path])
    far = float(np.max(np.linalg.norm(xs[:, None] - xs[None], axis=2))) if len(xs) > 1 else 0.0
    return len(path), far, path


def _fit(sup):
    """Least-squares path x(t), y(t): quadratic with 4+ points (gravity, curve), else straight line."""
    t = np.array(sorted(sup))
    x = np.array([sup[i][0] for i in t]); y = np.array([sup[i][1] for i in t])
    deg = 2 if len(t) >= 4 else 1
    return np.polyfit(t, x, deg), np.polyfit(t, y, deg)


def link(dets, fps, H=None):
    """dets: {offset: [[x, y, w, h, conf], ...]}; H: court -> image (1920x1080) or None.
    Returns dict(state, box, support, score, speed)."""
    if H is not None:
        Hinv = np.linalg.inv(np.asarray(H))
        dets = {t: [d for d in ds if on_court(d[0], d[1], Hinv)] for t, ds in dets.items()}
    dets = {t: sorted(ds, key=lambda d: -d[4])[:MAX_PER_FRAME] for t, ds in dets.items()}
    s = 60.0 / fps                                  # pixels per frame grow at lower fps
    v_min, v_max = V_MIN * s, V_MAX * s
    pts = [(int(t), d) for t, ds in dets.items() for d in ds]
    by_t = {}
    for t, d in pts:
        by_t.setdefault(t, []).append(d)
    best = None
    for ta, a in pts:
        for tb, b in pts:
            dt = tb - ta
            if not 0 < dt <= 2:
                continue
            vx, vy = (b[0] - a[0]) / dt, (b[1] - a[1]) / dt
            sp = math.hypot(vx, vy)
            if not v_min <= sp <= v_max:
                continue
            sup = {}
            for t, ds in by_t.items():
                px, py = a[0] + vx * (t - ta), a[1] + vy * (t - ta)
                tol = 6 + 0.25 * sp * abs(t - ta)       # room for gravity and spin over longer gaps
                d = min(ds, key=lambda d: (d[0] - px) ** 2 + (d[1] - py) ** 2)
                if math.hypot(d[0] - px, d[1] - py) <= tol:
                    sup[t] = d
            if len(sup) < 3:
                continue
            fx, fy = _fit(sup)                           # one refit on the smooth path, then re-collect
            sup2 = {}
            for t, ds in by_t.items():
                px, py = np.polyval(fx, t), np.polyval(fy, t)
                d = min(ds, key=lambda d: (d[0] - px) ** 2 + (d[1] - py) ** 2)
                if math.hypot(d[0] - px, d[1] - py) <= 6 + 0.04 * sp * abs(t):
                    sup2[t] = d
            if len(sup2) < 3:
                continue
            ts = sorted(sup2)
            path_sp = math.hypot(sup2[ts[-1]][0] - sup2[ts[0]][0], sup2[ts[-1]][1] - sup2[ts[0]][1]) / max(ts[-1] - ts[0], 1)
            if path_sp < v_min:
                continue
            score = (len(sup2), sum(d[4] for d in sup2.values()))
            if best is None or score > best[0]:
                best = (score, sup2, path_sp)
    at0 = dets.get("0", [])
    top0 = max((d[4] for d in at0), default=0.0)
    if best:
        (n, csum), sup, sp = best
        if n >= MIN_SUPPORT and (0 in sup or (min(sup) < 0 < max(sup))):
            sized = [d for d in sup.values() if d[2] > 0]
            bw = float(np.median([d[2] for d in sized])) if sized else 14.0
            bh = float(np.median([d[3] for d in sized])) if sized else 14.0
            if 0 in sup and sup[0][2] > 0:
                box = sup[0][:4]
            elif 0 in sup:
                box = [sup[0][0], sup[0][1], bw, bh]
            else:
                fx, fy = _fit(sup)
                box = [float(np.polyval(fx, 0)), float(np.polyval(fy, 0)), bw, bh]
            return {"state": "BALL", "box": box, "support": n, "score": round(csum, 2), "speed": round(sp, 1),
                    "interp": 0 not in sup, "path": {str(t): d for t, d in sup.items()}}
    if top0 < SURE_EMPTY_CONF and not best:
        return {"state": "EMPTY", "box": None, "support": 0, "score": 0, "speed": 0}
    return {"state": "UNSURE", "box": None, "support": best[0][0] if best else 0,
            "score": round(best[0][1], 2) if best else 0, "speed": round(best[2], 1) if best else 0}


FILL_MAX_GAP = 3      # frames to the nearest path point on each side of a filled frame


def label_frame(dets_long, extra, fps, Hc, use_motion=True, use_zoom=True):
    """Label frame 0 from its long window of candidates. Returns a result dict; result['box'] is set when a
    ball was found, with 'fill_sure' for a gap fill, else check is_sure() for a direct one."""
    k = k_for(fps)
    allc = with_extra(dets_long, extra, use_motion, use_zoom)
    short = {t: ds for t, ds in allc.items() if abs(int(t)) <= k}
    r = link(short, fps, Hc)
    if r["state"] == "BALL":
        n, far, _ = travel({int(t): d for t, d in r["path"].items()}, allc, fps, Hc)
        r["long_n"], r["travel"] = n, round(far, 1)
        if is_sure(r, fps):
            r["model_pts"] = sum(1 for d in r["path"].values() if d[2] > 0)
            r["path_pts"] = len(r["path"])
            r.pop("path", None)
            return r
    # gap filling: a sure path next to frame 0, followed through it
    best = None
    for centre in (-12, -8, -5, 5, 8, 12):
        sub = {str(int(t) - centre): ds for t, ds in allc.items() if abs(int(t) - centre) <= k}
        l = link(sub, fps, Hc)
        if l["state"] != "BALL":
            continue
        l["travel"] = 0
        seed = {int(t) + centre: d for t, d in l["path"].items()}
        n, far, path = travel(seed, allc, fps, Hc)
        l["travel"] = far
        if not is_sure(l, fps):
            continue
        before = [t for t in path if -FILL_MAX_GAP <= t < 0]; after = [t for t in path if 0 < t <= FILL_MAX_GAP]
        if 0 in path:
            pos = path[0][:2]
        elif before and after:
            ts = sorted(t for t in path if -8 <= t <= 8)
            fx = np.polyfit(ts, [path[t][0] for t in ts], min(2, len(ts) - 1)); fy = np.polyfit(ts, [path[t][1] for t in ts], min(2, len(ts) - 1))
            pos = (float(np.polyval(fx, 0)), float(np.polyval(fy, 0)))
        else:
            continue
        if best is None or n > best[0]:
            sized = [d for d in path.values() if d[2] > 0]
            bw = float(np.median([d[2] for d in sized])) if sized else 12.0
            bh = float(np.median([d[3] for d in sized])) if sized else 12.0
            gap = min(t for t in path if t > 0) - max(t for t in path if t < 0) if 0 not in path else 0
            best = (n, [pos[0], pos[1], bw, bh], round(far, 1), len(sized), gap)
    r.pop("path", None)
    if best:
        return {"state": "BALL", "box": best[1], "support": 0, "score": 0, "speed": 0, "travel": best[2],
                "long_n": best[0], "fill_sure": True, "model_pts": best[3], "path_pts": best[0], "gap": best[4]}
    return r



def main():
    if len(sys.argv) < 4 or sys.argv[1] != "detect":
        print(__doc__); return
    video, src = sys.argv[2], sys.argv[3]
    if os.path.isdir(src):
        frames = [frame_no(f) for f in glob.glob(os.path.join(src, "*.jpg"))]
    else:
        frames = [int(x) for x in open(src).read().split()]
    detect(video, [f for f in frames if f is not None])
    print(f"cached {len(frames)} frames for {video_id(video)}")


if __name__ == "__main__":
    main()
