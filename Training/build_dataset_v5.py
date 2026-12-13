"""Training set v4 = old hand-labeled San Ramon data (Roboflow v5 train/valid) + auto-labels from online matches
(sure/ straight in, reviewed/ = the ones Rudra said yes to). Test videos are never included.

Usage: python Training/build_dataset_v4.py   -> Training/datasets/ball_v4/{train,valid}/{images,labels} + data.yaml
About 1 in 10 auto-labeled frames goes to valid (spread over every video) so early stopping also sees new courts.
"""
import glob, os, random, shutil

OLD = "Training/roboflow_exports/v5"
AUTO = "Training/auto_labels"
OUT = "Training/datasets/ball_v4"
TEST = ("YI9KjALM9q8", "JReOUveKesY", "VmAJb-1wqdE")


def copy(img, split, name=None):
    name = name or os.path.basename(img)
    img = os.path.normpath(img)
    lbl = os.path.join(os.path.dirname(os.path.dirname(img)), "labels", os.path.basename(img).rsplit(".", 1)[0] + ".txt")
    shutil.copy(img, f"{OUT}/{split}/images/{name}")
    dst = f"{OUT}/{split}/labels/{name.rsplit('.', 1)[0]}.txt"
    if os.path.exists(lbl):
        shutil.copy(lbl, dst)
    else:
        open(dst, "w").close()   # no-ball frame


def main():
    random.seed(0)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for s in ("train", "valid"):
        os.makedirs(f"{OUT}/{s}/images"); os.makedirs(f"{OUT}/{s}/labels")
    n = {"old train": 0, "old valid": 0, "auto train": 0, "auto valid": 0}
    for split in ("train", "valid"):
        for img in glob.glob(f"{OLD}/{split}/images/*.jpg"):
            assert not os.path.basename(img).startswith(TEST)
            copy(img, split); n[f"old {split}"] += 1
    per_video = {}
    for vid_dir in sorted(glob.glob(f"{AUTO}/*/")):
        vid = os.path.basename(os.path.normpath(vid_dir))
        if vid.startswith("_") or vid in TEST:
            continue
        imgs = glob.glob(f"{vid_dir}sure/images/*.jpg") + glob.glob(f"{vid_dir}reviewed/images/*.jpg")
        per_video[vid] = len(imgs)
        for img in imgs:
            split = "valid" if random.random() < 0.1 else "train"
            copy(img, split, "auto_" + os.path.basename(img)); n[f"auto {split}"] += 1
    with open(f"{OUT}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(OUT)}\ntrain: train/images\nval: valid/images\nnc: 1\nnames: ['Tennis-Ball']\n")
    print(n); print("auto frames per video:", per_video)
    for split in ("train", "valid"):   # guard: a path slip once left every label empty
        files = glob.glob(f"{OUT}/{split}/labels/*.txt")
        boxed = sum(1 for f in files if os.path.getsize(f) > 0)
        print(f"{split}: {boxed} of {len(files)} pictures have a ball box")
        assert boxed > 0.5 * len(files), "labels missing: check the label paths"


if __name__ == "__main__":
    main()
