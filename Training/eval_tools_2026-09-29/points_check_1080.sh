# usage: points_check_1080.sh <weights.pt> <tag> [motion]  -> like points_check.sh, but every frame is shrunk to 1080p first and the
# ball model runs at imgsz 1280 (or $IMGSZ) (the 1080p filming plan, Dec 14); "motion" feeds the motion model three moments per picture.
# Coordinates go back to the video's 4K pixels, so the linker and point rules run unchanged.
set -e
SP="$(cd "$(dirname "$0")" && pwd)"; W="$1"; TAG="$2"; M=""
[ "$3" = "motion" ] && M="--motion"
cd "$SP/../../Code"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1; PY=../.venv/Scripts/python.exe
A="--width 1920 --imgsz ${IMGSZ:-1280} --half $M"
Z2=""; Z1=""
if [ -n "$ZOOM" ]; then   # ZOOM=1: also the far-court zoom pass (crop blown up to BALL_FAR_ZOOM_IMGSZ)
  Z2="--far-zoom-matrix ../Diagnostics/perspective_matrix_76a383379d90_auto.npy"
  Z1="--far-zoom-matrix ../Diagnostics/perspective_matrix_clip1_auto.npy"
fi
$PY "$SP/extract_with_model.py" "$W" ../Videos/tennis1_clip2.mp4 "$SP/cands_clip2_$TAG.csv" --end-frame 2800 $A $Z2 | tail -1
$PY "$SP/extract_with_model.py" "$W" ../Videos/tennis1_clip.mp4 "$SP/cands_clip1_$TAG.csv" $A $Z1 | tail -1
$PY "$SP/extract_with_model.py" "$W" ../Videos/tennis1_clip2.mp4 "$SP/cands_clip2full_$TAG.csv" $A $Z2 | tail -1
bash "$SP/score_all.sh" "$TAG" "$SP/cands_clip2_$TAG.csv" "$SP/cands_clip1_$TAG.csv" "$SP/cands_clip2full_$TAG.csv"
