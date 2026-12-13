# v4: start from today's production model (tennis_ball_v1) and keep training on old data + auto-labeled online
# matches (build_dataset_v4.py). Same image size as the app (1280). Script file + workers=0: Windows hangs otherwise.
from ultralytics import YOLO

DATA = r"C:\Users\rudra\Downloads\Projects\Tennis Performance App\Training\datasets\ball_v4\data.yaml"

if __name__ == "__main__":
    m = YOLO(r"C:\Users\rudra\Downloads\Projects\Tennis Performance App\Models\tennis_ball_v1.pt")
    r = m.train(data=DATA, epochs=60, imgsz=1280, batch=8, name="tennis_ball_v4", patience=12,
                workers=0, save=True, plots=True)
    print("SAVE_DIR", m.trainer.save_dir)
