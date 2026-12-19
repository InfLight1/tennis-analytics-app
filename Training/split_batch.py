# Split each online training batch's full/ set into label_first/ (every other frame, spread over the match) and later/.
# Usage: .venv\Scripts\python.exe Training\split_batch.py Training\batch_online
import os, sys, glob, shutil
root = sys.argv[1]
for vid in sorted(os.listdir(root)):
    src = os.path.join(root, vid, "full")
    if not os.path.isdir(os.path.join(src, "images")): continue
    imgs = sorted(glob.glob(os.path.join(src, "images", "*.jpg")))
    for i, f in enumerate(imgs):
        part = "label_first" if i % 2 == 0 else "later"
        for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
            s = os.path.join(src, kind, os.path.basename(f)[:-4] + ext)
            d = os.path.join(root, vid, part, kind); os.makedirs(d, exist_ok=True)
            if os.path.exists(s): shutil.copy2(s, d)
        shutil.copy2(os.path.join(src, "data.yaml"), os.path.join(root, vid, part, "data.yaml"))
    print(vid, len(imgs), "->", (len(imgs) + 1) // 2, "label_first")
