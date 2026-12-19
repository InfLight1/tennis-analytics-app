"""Independent 50-frame check per training source.

Run python Training/label_quality.py --prepare once, review_labels.py --spot,
then python Training/label_quality.py. Never overwrites a queue or answers.
The sample covers unique frames in both sure pools, before oversampling.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from video_splits import audit, check_names, training_video

POOL = Path(__file__).resolve().parent / "auto_labels"
REVIEWS = Path(__file__).resolve().parent / "spot_review"
N = 50


def sample(folder):
    """Fingerprint source labels. Pick distinct frames by stable hash order."""
    vid = training_video(folder.name)
    frames = {}
    digest = hashlib.sha256()
    for group in ("sure", "sure_near"):
        for image in sorted((folder / group / "images").glob("*.jpg")):
            check_names([image])
            name = image.stem
            if not name.startswith(vid + "_f"):
                raise ValueError(f"Unexpected source name {image}")
            text = (folder / group / "labels" / f"{name}.txt").read_text()
            cls, x, y, w, h = text.split()
            if cls != "0" or not all(0 < float(n) <= 1 for n in (x, y, w, h)):
                raise ValueError(f"Invalid ball label for {image}")
            box = [float(n)*s for n, s in zip((x, y, w, h), (1920, 1080, 1920, 1080))]
            if name in frames and frames[name]["box"] != box:
                raise ValueError(f"Conflicting auto-labels for {name}")
            digest.update(json.dumps([group, name, box]).encode())
            frames[name] = dict(name=name, side="spot", group=group, box=box)
    names = sorted(frames, key=lambda name: hashlib.sha256(name.encode()).digest())
    return digest.hexdigest(), [frames[n] for n in names[:N]]


def source(folder, row):
    return folder / row["group"] / "images" / (row["name"] + ".jpg")


def status(folder, prepare=False):
    fingerprint, rows = sample(folder)
    review = REVIEWS / folder.name / "review"
    if len(rows) < N:
        return "incomplete", f"only {len(rows)} distinct frames"
    if prepare and not review.exists():
        review.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=review.parent) as tmp:
            staging = Path(tmp) / "queue"
            (staging / "images").mkdir(parents=True)
            for item in rows:
                shutil.copyfile(source(folder, item), staging / "images" / (item["name"] + ".jpg"))
            (staging / "review.json").write_text(json.dumps(rows))
            (staging / "pool.sha256").write_text(fingerprint)
            staging.rename(review)
    if not review.exists():
        return "incomplete", "run Training/label_quality.py --prepare"
    if ((review / "pool.sha256").read_text() != fingerprint
            or json.loads((review / "review.json").read_text()) != rows):
        return "stale", "labels changed, retain and archive the previous review separately"
    answers = review / "decisions.json"
    dec = json.loads(answers.read_text()) if answers.exists() else {}
    checked = right = 0
    for item in rows:
        d = dec.get(item["name"])
        if d is None or d.get("skip"):
            continue
        if source(folder, item).read_bytes() != (review / "images" / (item["name"] + ".jpg")).read_bytes():
            return "stale", "source image changed"
        checked += 1
        right += int(d.get("ok") is True and d.get("box") == item["box"])
    state = "incomplete" if checked < N else "pass" if 100*right >= 95*N else "fail"
    return state, f"{checked}/{N} checked, {right} right"


def rejected_frames(vid):
    """Exclude every copy of a rejected source frame, including far crops."""
    review = REVIEWS / vid / "review"
    path = review / "decisions.json"
    if not path.exists():
        return set()
    answers = json.loads(path.read_text())
    return {row["name"] for row in json.loads((review / "review.json").read_text())
            if (d := answers.get(row["name"])) and not d.get("skip")
            and (d.get("ok") is not True or d.get("box") != row["box"])}


def require_approved(dataset):
    """Check existing exports too. Rebuilding the source pool doesn't update an old export."""
    audit(dataset)
    sources = {}
    for split in ("train", "valid"):
        for img in (Path(dataset) / split / "images").glob("*.jpg"):
            match = re.fullmatch(r"(?:sure_near|sure|reviewed|far)_r\d+_(.{11})_f\d+", img.stem)
            if match:
                vid = training_video(match.group(1))
                sources.setdefault(vid, set()).add(img.stem[match.start(1):])
            elif img.stem.startswith(("sure_", "reviewed_", "far_")):
                raise ValueError(f"Unrecognized source: {img.name}")
    problems = {}
    for vid in sorted(sources):
        state, reason = status(POOL / vid)
        if state != "pass":
            problems[vid] = f"{state} ({reason})"
        elif bad := sources[vid] & rejected_frames(vid):
            problems[vid] = f"rejected frames in export: {sorted(bad)}"
    if problems:
        raise ValueError(f"Cannot use unapproved training sources. Check Training/label_quality.py. {problems}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    for folder in sorted(POOL.iterdir()):
        if folder.is_dir() and not folder.name.startswith("_"):
            print(folder.name, *status(folder, args.prepare))


if __name__ == "__main__":
    main()
