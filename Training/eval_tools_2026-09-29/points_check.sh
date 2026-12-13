# usage: points_check.sh <weights.pt> <tag> [zoom]  -> dumps the 3 clips with that ball model (zoom: plus the
# far-court zoom pass), then score_all.sh. Today's model (v1) scores 18/20 offline.
set -e
SP="$(cd "$(dirname "$0")" && pwd)"; W="$1"; TAG="$2"
cd "$SP/../../Code"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1; PY=../.venv/Scripts/python.exe
Z2=""; Z1=""
if [ "$3" = "zoom" ]; then
  Z2="--far-zoom-matrix ../Diagnostics/perspective_matrix_76a383379d90_auto.npy"
  Z1="--far-zoom-matrix ../Diagnostics/perspective_matrix_clip1_auto.npy"
fi
$PY "$SP/extract_with_model.py" "$W" ../Videos/tennis1_clip2.mp4 "$SP/cands_clip2_$TAG.csv" --end-frame 2800 --imgsz 2560 --half $Z2 | tail -1
$PY "$SP/extract_with_model.py" "$W" ../Videos/tennis1_clip.mp4 "$SP/cands_clip1_$TAG.csv" --imgsz 2560 --half $Z1 | tail -1
$PY "$SP/extract_with_model.py" "$W" ../Videos/tennis1_clip2.mp4 "$SP/cands_clip2full_$TAG.csv" --imgsz 2560 --half $Z2 | tail -1
bash "$SP/score_all.sh" "$TAG" "$SP/cands_clip2_$TAG.csv" "$SP/cands_clip1_$TAG.csv" "$SP/cands_clip2full_$TAG.csv"
