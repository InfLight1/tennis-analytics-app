"""Picture sheets of auto-labels for a person to check by eye.

Usage: python Training/make_label_sheets.py [grade json] [out folder] [verdict filter...]
Each tile = one frame, scaled down: yellow ring = auto-label, green square = hand label (if any),
with a zoomed inset around the auto-label (or the hand label) so tiny far balls are visible.
"""
import glob, json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import auto_label as al  # noqa: E402

TW, TH = 640, 360      # tile
ZOOM = 160             # zoom inset side, px of the 1920x1080 frame shown at 2x


def read_frame(vid, fn, cache={}):
    if vid not in cache:
        cache[vid] = cv2.VideoCapture(glob.glob(f"Training/online_videos/{vid}*.mp4")[0])
    cap = cache[vid]
    cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
    ok, fr = cap.read()
    if fr.shape[1] != al.W:
        fr = cv2.resize(fr, (al.W, al.H), interpolation=cv2.INTER_AREA)
    return al.mask_frame(fr, vid)


def tile(row):
    fr = read_frame(row["vid"], row["frame"])
    box = row["result"].get("box")
    truth = row.get("truth") or []
    for cx, cy, w, h in truth:
        cv2.rectangle(fr, (int(cx - w / 2 - 4), int(cy - h / 2 - 4)), (int(cx + w / 2 + 4), int(cy + h / 2 + 4)), (0, 220, 0), 2)
    if box:
        cv2.circle(fr, (int(box[0]), int(box[1])), int(max(box[2], box[3]) / 2 + 9), (0, 230, 255), 2)
    centre = box[:2] if box else (truth[0][:2] if truth else None)
    small = cv2.resize(fr, (TW, TH), interpolation=cv2.INTER_AREA)
    if centre:
        x0 = int(min(max(centre[0] - ZOOM / 2, 0), al.W - ZOOM)); y0 = int(min(max(centre[1] - ZOOM / 2, 0), al.H - ZOOM))
        z = cv2.resize(fr[y0:y0 + ZOOM, x0:x0 + ZOOM], (ZOOM, ZOOM), interpolation=cv2.INTER_NEAREST)
        small[TH - ZOOM:TH, TW - ZOOM:TW] = z
        cv2.rectangle(small, (TW - ZOOM, TH - ZOOM), (TW - 1, TH - 1), (255, 255, 255), 1)
    r = row["result"]
    label = f"{row['vid'][:5]} f{row['frame']} {r['state']} n={r.get('support', 0)} v={r.get('speed', 0)}"
    cv2.rectangle(small, (0, 0), (TW, 22), (0, 0, 0), -1)
    cv2.putText(small, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if "verdict" in row:
        cv2.putText(small, row["verdict"], (6, TH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(small, row["verdict"], (6, TH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return small


def sheet(rows, path, cols=3, per=12):
    for p in range(0, len(rows), per):
        tiles = [tile(r) for r in rows[p:p + per]]
        while len(tiles) % cols:
            tiles.append(np.zeros((TH, TW, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        out = path if p == 0 else path.replace(".jpg", f"_{p // per + 1}.jpg")
        cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "Training/auto_label_grade.json"
    out = sys.argv[2] if len(sys.argv) > 2 else "Training/auto_label_sheets"
    want = sys.argv[3:]
    rows = json.load(open(src))
    os.makedirs(out, exist_ok=True)
    groups = {}
    for r in rows:
        groups.setdefault(r.get("verdict", r["result"]["state"]), []).append(r)
    for v, rs in groups.items():
        if want and v not in want:
            continue
        sheet(rs, os.path.join(out, v.split(" (")[0].replace(" ", "_") + ".jpg"))


if __name__ == "__main__":
    main()
