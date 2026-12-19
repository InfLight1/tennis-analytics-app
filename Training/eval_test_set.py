"""Score a ball model on the hand-labeled test set, one line per video.

Usage: python Training/eval_test_set.py [model.pt] [export_dir]
Groups test frames by video id (file name prefix). Measures what the app cares about:
  found      = ball frames where a box (conf >= CONF) lands on the real ball
  top pick   = ball frames where the model's most confident box is the real ball
  false/frm  = boxes per frame that are not the real ball (other courts, lights, posts)
  empty hit  = no-ball frames where the model still drew a box
"""
import sys, glob, os, collections
import numpy as np

CONF = 0.3          # config.BALL_CONF_THRESHOLD
LOW_CONF = 0.15     # config.BALL_LINK_CONF_MIN (what the linker sees)
IMGSZ_PER_WIDTH = 1 / 1.5   # config.ball_inference_imgsz


def group_of(name):
    n = os.path.basename(name)
    for vid in ("VmAJb-1wqdE", "YI9KjALM9q8", "JReOUveKesY"):
        if n.startswith(vid):
            return vid
    return "san_ramon_old"   # NOTE: old frames label every ball on court (up to 55), so "top pick" and "false" are not comparable


def load_truth(lbl, w, h):
    out = []
    if os.path.exists(lbl):
        for line in open(lbl):
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = map(float, p[1:5])
                out.append((cx * w, cy * h, bw * w, bh * h))
    return out


def matches(px, py, t):
    cx, cy, bw, bh = t
    tol = max(12.0, 1.5 * max(bw, bh))   # pixels; tiny far balls still get a fair window
    return (px - cx) ** 2 + (py - cy) ** 2 <= tol ** 2


def main():
    from ultralytics import YOLO
    from PIL import Image
    model_path = sys.argv[1] if len(sys.argv) > 1 else "Models/tennis_ball_v1.pt"
    export = sys.argv[2] if len(sys.argv) > 2 else "Training/roboflow_exports/v5"
    model = YOLO(model_path)
    imgs = sorted(glob.glob(os.path.join(export, "test", "images", "*.jpg")))
    stats = collections.defaultdict(lambda: collections.Counter())
    vm_seen = {}
    for f in imgs:
        g = group_of(f)
        if g == "VmAJb-1wqdE":
            # each VmAJb frame was uploaded twice: full frame and 4K far-court crop
            base = os.path.basename(f).split("_jpg.rf.")[0]
            vm_seen.setdefault(base, []).append(f)
        w, h = Image.open(f).size
        lbl = f.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
        truth = load_truth(lbl, w, h)
        imgsz = int(round(w * IMGSZ_PER_WIDTH / 32) * 32)
        r = model(f, conf=LOW_CONF, imgsz=imgsz, verbose=False)[0]
        boxes = [(float(b[0]), float(b[1]), float(c)) for b, c in
                 zip(r.boxes.xywh.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        if g != "VmAJb-1wqdE":
            _score(stats[g], truth, boxes, f)
    # split VmAJb into full vs far crop by matching against the local batch folders
    _split_vm(stats, vm_seen, model, export)
    order = ["YI9KjALM9q8", "JReOUveKesY", "VmAJb-1wqdE (full)", "VmAJb-1wqdE (far crop)", "san_ramon_old"]
    print(f"\nModel {model_path}, conf >= {CONF}\n")
    print(f"{'video':26} {'frames':>6} {'ball':>5} {'found':>7} {'top pick':>9} {'false/frm':>10} {'empty hit':>10} {'found@0.15':>11}")
    for g in order:
        s = stats.get(g)
        if not s:
            continue
        ball, empty = s["ball"], s["empty"]
        pct = lambda a, b: f"{100 * a / b:5.0f}%" if b else "   -"
        print(f"{g:26} {s['n']:>6} {ball:>5} {pct(s['found'], ball):>7} {pct(s['top'], ball):>9} "
              f"{s['false'] / max(s['n'], 1):>10.2f} {pct(s['empty_hit'], empty):>10} {pct(s['found_low'], ball):>11}")


def _score(s, truth, boxes, f):
    hi = [b for b in boxes if b[2] >= CONF]
    s["n"] += 1
    if truth:
        s["ball"] += 1
        t = truth[0]
        if any(matches(x, y, t) for x, y, _ in hi):
            s["found"] += 1
        if any(matches(x, y, t) for x, y, _ in boxes):
            s["found_low"] += 1
        if hi:
            best = max(hi, key=lambda b: b[2])
            if matches(best[0], best[1], t):
                s["top"] += 1
    else:
        s["empty"] += 1
        if hi:
            s["empty_hit"] += 1
    s["false"] += sum(1 for x, y, _ in hi if not any(matches(x, y, t) for t in truth))


def _split_vm(stats, vm_seen, model, export):
    """Rescore VmAJb frames into full / far-crop groups (same names, different pictures)."""
    from PIL import Image
    local = "Training/batch_online_test/VmAJb-1wqdE"
    small = lambda p: np.asarray(Image.open(p).convert("L").resize((160, 90)), dtype=float)
    for base, files in vm_seen.items():
        name = base.replace("Julian-Nguyen", "Julian Nguyen") + ".jpg"
        ref_full, ref_far = os.path.join(local, "full/images", name), os.path.join(local, "far/images", name)
        for f in files:
            x = small(f)
            g = "VmAJb-1wqdE (full)"
            if os.path.exists(ref_full) and os.path.exists(ref_far):
                if abs(x - small(ref_far)).mean() < abs(x - small(ref_full)).mean():
                    g = "VmAJb-1wqdE (far crop)"
            w, h = Image.open(f).size
            lbl = f.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
            truth = load_truth(lbl, w, h)
            r = model(f, conf=LOW_CONF, imgsz=int(round(w * IMGSZ_PER_WIDTH / 32) * 32), verbose=False)[0]
            boxes = [(float(b[0]), float(b[1]), float(c)) for b, c in
                     zip(r.boxes.xywh.cpu().numpy(), r.boxes.conf.cpu().numpy())]
            _score(stats[g], truth, boxes, f)


if __name__ == "__main__":
    main()
