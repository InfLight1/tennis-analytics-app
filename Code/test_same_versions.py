"""The live app must see what the laptop saw when everything was tuned and measured.

A newer or older ultralytics can answer from another output layer of the same player model: 8.4.87 online against
8.4.164 here moved every player box a little and lost 5% of them.
"""
import re
from importlib.metadata import version
from pathlib import Path

import config

LIVE = (Path(__file__).resolve().parent.parent / "modal_app.py").read_text(encoding="utf-8")
GPU_IMAGE = LIVE[LIVE.index("gpu_image = "):LIVE.index("app.function")]


def test_detection_runs_on_the_same_versions():
    for name in ("ultralytics", "supervision", "opencv-python"):
        live = re.search(rf'"{name}==([\d.]+)"', GPU_IMAGE).group(1)
        assert live == version(name), f"{name}: {live} online, {version(name)} here"


def test_players_come_from_the_layer_everything_was_tuned_on():
    from ultralytics import YOLO
    assert not YOLO(str(config.PLAYER_MODEL_PATH)).model.end2end


if __name__ == "__main__":
    test_detection_runs_on_the_same_versions()
    test_players_come_from_the_layer_everything_was_tuned_on()
    print("ok")
