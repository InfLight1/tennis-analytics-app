# usage: points_check.sh <weights.pt> <tag>  -> dumps the 3 clips with that ball model, then score_all.sh (18/20 = today's model)
set -e
SP="$(cd "$(dirname "$0")" && pwd)"; W="$1"; TAG="$2"
cd "$SP/../../Code"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1; PY=../.venv/Scripts/python.exe
$PY "$SP/extract_with_model.py" "$W" ../Videos/tennis1_clip2.mp4 "$SP/cands_clip2_$TAG.csv" --end-frame 2800 --imgsz 2560 --half | tail -1
$PY "$SP/extract_with_model.py" "$W" ../Videos/tennis1_clip.mp4 "$SP/cands_clip1_$TAG.csv" --imgsz 2560 --half | tail -1
$PY "$SP/extract_with_model.py" "$W" ../Videos/tennis1_clip2.mp4 "$SP/cands_clip2full_$TAG.csv" --imgsz 2560 --half | tail -1
bash "$SP/score_all.sh" "$TAG" "$SP/cands_clip2_$TAG.csv" "$SP/cands_clip1_$TAG.csv" "$SP/cands_clip2full_$TAG.csv"
