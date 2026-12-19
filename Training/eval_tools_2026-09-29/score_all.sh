# usage: score_all.sh <tag> <clip2_0-2800 cands> <clip1 cands> <clip2 full cands>
set -eo pipefail
SP="$(cd "$(dirname "$0")" && pwd)"; cd "$SP/../../Code"
export PYTHONIOENCODING=utf-8; PY=../.venv/Scripts/python.exe
S2=""; S1=""   # SOUND=1: the videos' audio checks the guessed hits
[ -n "$SOUND" ] && S2="--sound-video ../Videos/tennis1_clip2.mp4" && S1="--sound-video ../Videos/tennis1_clip.mp4"
J=$($PY offline_eval.py --cands "$2" --players ../raw_detection_pad20.csv --matrix ../Diagnostics/perspective_matrix_76a383379d90_auto.npy --gt ../ground_truth_events.csv --frame-height 2160 --max-frame 2800 $S2 2>&1 | grep "frame + type" | sed 's/.*F1/F1/')
H=$($PY offline_eval.py --cands "$3" --players ../Diagnostics/raw_players_clip1.csv --matrix ../Diagnostics/perspective_matrix_clip1_auto.npy --gt legacy/ground_truth_events.csv --frame-height 2160 $S1 2>&1 | grep "frame + type" | sed 's/.*F1/F1/')
O=$($PY offline_full_report.py --cands "$4" --players ../Diagnostics/raw_players_clip2_full.csv --matrix ../Diagnostics/perspective_matrix_76a383379d90_auto.npy --frame-height 2160 --out-dir "$SP/rep_$1" --gt-points ../ground_truth_points.csv $S2 2>&1 | grep -E "END-TO-END|winner OK|decided" | sed 's/ *(rest.*//; s/ *<-.*//' | tr -s ' ' | paste -sd'|')
echo "$1 | development only, inferred first faults | job typed $J | hold-out typed $H | $O"
