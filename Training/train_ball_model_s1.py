"""s1: the motion ball model m3 trained further on simulated fast balls (build_dataset_streaks.py), at the full size the app uses.
Script file + workers=0: Windows hangs otherwise. After a restart: `python Training/train_ball_model_s1.py resume`."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs/detect/tennis_ball_s1"

if __name__ == "__main__":
    from ultralytics import YOLO
    if sys.argv[1:] == ["resume"]:
        m = YOLO(RUN / "weights/last.pt")
        m.train(resume=True)
    else:
        m = YOLO(ROOT / "runs/detect/tennis_ball_m3/weights/best.pt")
        # mosaic off: it shrinks pictures, and balls must keep the size they have in the app
        m.train(data=str(ROOT / "Training/datasets/ball_s1/data.yaml"), epochs=int(sys.argv[1]) if sys.argv[1:] else 8, imgsz=1280,
                batch=8, name=RUN.name, project=str(RUN.parent), exist_ok=True, optimizer="SGD", lr0=0.002, lrf=0.05,
                warmup_epochs=0.3, mosaic=0.0, scale=0.2, translate=0.05, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, workers=0, plots=False)
    print("SAVE_DIR", m.trainer.save_dir)
