# v6: same balanced set as v5, but start from v1 (the live model, best on near balls and San Ramon) and train
# gently (low learning rate, backbone frozen) so it keeps v1's near-side skill while learning far/night balls.
# Script file + workers=0: Windows hangs otherwise. After a restart: `python Training/train_ball_model_v6.py resume`.
import sys

from pathlib import Path
from label_quality import require_approved

ROOT = r"C:\Users\rudra\Downloads\Projects\Tennis Performance App"
DATA = ROOT + r"\Training\datasets\ball_v5\data.yaml"
START = ROOT + r"\Models\tennis_ball_v1.pt"
LAST = ROOT + r"\runs\detect\tennis_ball_v6\weights\last.pt"

if __name__ == "__main__":
    require_approved(Path(DATA).parent)
    from ultralytics import YOLO
    if sys.argv[1:] == ["resume"]:
        m = YOLO(LAST)
        m.train(resume=True)
    else:
        m = YOLO(START)
        m.train(data=DATA, epochs=15, imgsz=1280, batch=8, name="tennis_ball_v6", patience=5, freeze=10,
                lr0=0.002, lrf=0.1, warmup_epochs=1, workers=0, save=True, plots=True, project=ROOT + r"\runs\detect")
    print("SAVE_DIR", m.trainer.save_dir)
