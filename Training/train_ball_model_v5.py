# v5: start from v4 (already better on the far side) and train on build_dataset_v5.py (adds near-side balls and
# far-court close-ups). Same image size as the app (1280). Script file + workers=0: Windows hangs otherwise.
# If Windows restarts mid-run: `python Training/train_ball_model_v5.py resume` carries on from last.pt.
import sys

from pathlib import Path
from label_quality import require_approved

ROOT = r"C:\Users\rudra\Downloads\Projects\Tennis Performance App"
DATA = ROOT + r"\Training\datasets\ball_v5\data.yaml"
START = ROOT + r"\runs\detect\tennis_ball_v4\weights\best.pt"
LAST = ROOT + r"\runs\detect\tennis_ball_v5\weights\last.pt"

if __name__ == "__main__":
    require_approved(Path(DATA).parent)
    from ultralytics import YOLO
    if sys.argv[1:] == ["resume"]:
        m = YOLO(LAST)
        m.train(resume=True)
    else:
        m = YOLO(START)
        m.train(data=DATA, epochs=30, imgsz=1280, batch=8, name="tennis_ball_v5", patience=8,
                workers=0, save=True, plots=True)
    print("SAVE_DIR", m.trainer.save_dir)
