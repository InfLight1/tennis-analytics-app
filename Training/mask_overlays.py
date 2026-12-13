# Black out on-screen overlays (scoreboards, mini-maps, app logos) in online-video label batches,
# and drop pre-labels that fall inside them, so the ball model never learns from overlay graphics.
# Usage: .venv\Scripts\python.exe Training\mask_overlays.py Training\batch_online\<video_id>
import os, sys, glob
import cv2

SV = [(0, 0, 0.28, 0.22), (0.83, 0, 1, 0.46), (0.71, 0.82, 1, 1)]  # scoreboard, mini-map + shot box, logo
MASKS = {  # (x0, y0, x1, y1) as fractions of the full frame
    "5lNqTW9qFqs": SV, "lUI09mQGEdA": SV, "hjDXclS8FCo": SV, "oKb5BrB7vNg": SV, "YI9KjALM9q8": SV,
    "JReOUveKesY": [(0, 0, 0.31, 0.14)], "XD7pOGqj5AI": [(0, 0, 0.31, 0.15)],
    "KzFiUhCXeZU": [(0, 0, 0.16, 0.17)], "VmAJb-1wqdE": [(0, 0, 0.33, 0.18)],
    "mqlqrA7Vk7Q": [(0, 0, 0.36, 0.26)], "uyj3iAuMBCU": [(0, 0, 0.27, 0.21)],
    "pW4225TgwH8": [(0, 0.81, 0.23, 1)], "t0JCK2q9aZU": [(0.09, 0.83, 0.42, 0.98)],
    "-U3hxOdgGVk": [], "FHKh3CLIxMA": [],
}
# far/ crops are the top-centre 1920x1080 of a 3840x2160 frame: x 0.25-0.75, y 0-0.5 of the full frame
VIEWS = {"full": (0, 0, 1, 1), "far": (0.25, 0, 0.75, 0.5)}


def main(batch):
    vid = os.path.basename(os.path.normpath(batch))
    masks = MASKS[vid]
    for view, (vx0, vy0, vx1, vy1) in VIEWS.items():
        imgs = glob.glob(f"{batch}/{view}/images/*.jpg")
        # mask in this view's own fractions
        local = []
        for x0, y0, x1, y1 in masks:
            a, b = (x0 - vx0) / (vx1 - vx0), (y0 - vy0) / (vy1 - vy0)
            c, d = (x1 - vx0) / (vx1 - vx0), (y1 - vy0) / (vy1 - vy0)
            a, b, c, d = max(a, 0), max(b, 0), min(c, 1), min(d, 1)
            if c > a and d > b: local.append((a, b, c, d))
        dropped = 0
        for f in imgs:
            im = cv2.imread(f); H, W = im.shape[:2]
            for a, b, c, d in local:
                im[int(b * H):int(d * H), int(a * W):int(c * W)] = 0
            cv2.imwrite(f, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lf = os.path.join(os.path.dirname(os.path.dirname(f)), "labels", os.path.basename(f)[:-4] + ".txt")
            if os.path.exists(lf):
                keep = []
                for line in open(lf):
                    _, cx, cy, *_ = map(float, line.split())
                    if any(a <= cx <= c and b <= cy <= d for a, b, c, d in local): dropped += 1
                    else: keep.append(line)
                open(lf, "w").writelines(keep)
        print(f"{vid}/{view}: {len(imgs)} images, {len(local)} masks, {dropped} pre-labels dropped")


if __name__ == "__main__":
    main(sys.argv[1])
