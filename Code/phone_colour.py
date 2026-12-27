"""iPhones film in HDR (HLG) unless that is switched off. Read as normal video, such a picture is flat and dark.

normal() puts brightness and colour back, for telling the outfits apart and for the clips. Not for the camera step: the white
lines can't get brighter, a sunny court does, and then the lines no longer stand out (70 -> 48 of 103 winners right on a real
HDR match). Not for the ball finder either: no better there on the same match (66 right)."""
import subprocess

import cv2
import numpy as np

# brightness in the HDR picture -> in a normal one. Exact up to 0.61; above it squeezed, so that what is brighter than a
# normal picture can show (sun on white) keeps some shape instead of turning into one white patch.
CURVE = [(0, 0), (.13, .14), (.25, .29), (.38, .43), (.51, .57), (.61, .71), (.69, .84), (.75, .92), (.85, .97), (1, 1)]
TABLE = (np.interp(np.arange(256) / 255, *zip(*CURVE)) * 255).round().astype(np.uint8)
# then red, green and blue out of the three HDR colours, which reach further (BT.2020): the best fit over every colour a
# normal picture can show, with greys kept grey
COLOURS = np.array([[1.52, -.45, -.07], [-.22, 1.24, -.02], [-.04, -.04, 1.08]])
# the same as an ffmpeg filter, for pictures on their way into a normal video
FILTER = ("format=gbrp,curves=all='" + " ".join(f"{x}/{y}" for x, y in CURVE) + "',"
          "colorchannelmixer=" + ":".join(f"{a}{b}={COLOURS[i, j]}" for i, a in enumerate("rgb") for j, b in enumerate("rgb"))
          + ",scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709")


def is_hdr(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer", "-of",
                          "csv=p=0", str(video)], capture_output=True, text=True).stdout
    return "arib-std-b67" in out


def normal(frame):
    return cv2.transform(cv2.LUT(frame, TABLE), COLOURS[::-1, ::-1])       # OpenCV's order is blue, green, red
