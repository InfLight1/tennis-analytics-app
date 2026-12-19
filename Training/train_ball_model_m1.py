# m1: motion ball model. Input = three moments in grey (Code/motion_frames.py), so colour shifts are off
# (they would mix the moments); brightness changes and flips stay. Starts from v1 with everything trainable,
# since the first layers must learn to read motion instead of colour.
# Script file + workers=0: Windows hangs otherwise. After a restart: `python Training/train_ball_model_m1.py resume`.
import sys

from pathlib import Path
from label_quality import require_approved

ROOT = r"C:\Users\rudra\Downloads\Projects\Tennis Performance App"
DATA = ROOT + r"\Training\datasets\ball_m1\data.yaml"
START = ROOT + r"\Models\tennis_ball_v1.pt"
LAST = ROOT + r"\runs\detect\tennis_ball_m1\weights\last.pt"

if __name__ == "__main__":
    require_approved(Path(DATA).parent)
    from ultralytics import YOLO
    if sys.argv[1:] == ["resume"]:
        m = YOLO(LAST)
        m.train(resume=True)
    else:
        # `python Training/train_ball_model_m1.py 25 from <weights.pt> <name>`: keep training an earlier run on a rebuilt set
        start, name = (sys.argv[3], sys.argv[4]) if sys.argv[2:3] == ["from"] else (START, "tennis_ball_m1")
        m = YOLO(start)
        m.train(data=DATA, epochs=int(sys.argv[1]) if sys.argv[1:] else 30, imgsz=1280, batch=8, name=name,
                patience=8, lr0=0.005, lrf=0.1, warmup_epochs=1, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3,
                workers=0, save=True, plots=True, project=ROOT + r"\runs\detect", exist_ok=True)
    print("SAVE_DIR", m.trainer.save_dir)
