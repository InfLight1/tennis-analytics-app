"""Picture sheet straight from an auto_labels folder (images + labels), to judge labels by eye.
Usage: python Training/sheet_from_folder.py <folder with images/ and labels/> <out.jpg> [max]"""
import glob, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import make_label_sheets as ms

folder, out = sys.argv[1], sys.argv[2]
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 24
tiles = []
for f in sorted(glob.glob(f"{folder}/images/*.jpg"))[:mx]:
    im = cv2.imread(f); H, W = im.shape[:2]
    p = open(f.replace("images", "labels")[:-4] + ".txt").read().split()
    cx, cy, w, h = float(p[1]) * W, float(p[2]) * H, float(p[3]) * W, float(p[4]) * H
    cv2.circle(im, (int(cx), int(cy)), int(max(w, h) / 2 + 9), (0, 230, 255), 2)
    small = cv2.resize(im, (ms.TW, ms.TH), interpolation=cv2.INTER_AREA)
    Z = ms.ZOOM
    x0 = int(min(max(cx - Z / 2, 0), W - Z)); y0 = int(min(max(cy - Z / 2, 0), H - Z))
    small[ms.TH - Z:, ms.TW - Z:] = im[y0:y0 + Z, x0:x0 + Z]
    cv2.putText(small, os.path.basename(f)[:-4], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(small)
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
print(out)
