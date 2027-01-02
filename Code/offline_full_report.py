"""
offline_full_report.py -- the whole CPU chain modal_app runs (linker ->
transform -> analysis -> shot_type -> identity -> outcomes -> scoring ->
report) from saved raw detections, locally, in ~1 minute. Use it to see what
the REPORT says after a change, not just event F1.

Usage:
  python offline_full_report.py --cands ../Diagnostics/raw_ball_cands_clip2_full_imgsz2560_fp16.csv \
      --players ../Diagnostics/raw_players_clip2_full.csv \
      --matrix ../Diagnostics/perspective_matrix_76a383379d90_4corner.npy \
      --frame-height 2160 --out-dir ../offline_report [--gt ../ground_truth_events.csv]
"""

import argparse
import importlib
import os

import numpy as np
import pandas as pd

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--players", required=True)
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--frame-height", type=int, required=True)
    ap.add_argument("--frame-width", type=int, help="Width of the candidate coordinate space (default 16:9)")
    ap.add_argument("--match-type", choices=("singles", "doubles"), default="singles")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gt", help="optional event ground truth to score")
    ap.add_argument("--gt-points", help="optional ground_truth_points.csv to score outcomes")
    ap.add_argument("--video", help="video file: tell players apart by clothing colour")
    ap.add_argument("--names", help="player names: near end at the start, then far (comma-separated)")
    ap.add_argument("--fps", type=float, help="video frame rate: adds video times for each pattern")
    ap.add_argument("--camera", help="camera path (camera_steady.save_path): corrects for a bumped or swaying phone")
    ap.add_argument("--marked-at", type=float, default=0.0, help="second of --video the court was marked on")
    ap.add_argument("--whisper", help="Whisper's weights (Training/pack_whisper.py): listen for the score being called")
    ap.add_argument("--looks", help="what the players look like (player_looks, .npz): who hits, and who is at which end")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()

    config.FRAME_HEIGHT = a.frame_height
    config.MATCH_TYPE = a.match_type
    import analysis, detection_merge, transform, shot_type, player_identity, rally_outcomes, scoring, report
    analysis = importlib.reload(analysis)

    os.makedirs(a.out_dir, exist_ok=True)
    P = {k: os.path.join(a.out_dir, v) for k, v in dict(
        raw="raw_detection.csv", match="match_data.csv", events="rally_events.csv",
        resolved="rally_events_resolved.csv", stable="rally_events_stable.csv",
        rj="match_report.json", rt="match_report.txt").items()}

    cands = pd.read_csv(a.cands)
    players = pd.read_csv(a.players)
    frame_w = a.frame_width or round(a.frame_height * 16 / 9)
    fps = a.fps or config.TRACKER_FRAME_RATE
    camera = None
    if a.camera:
        import camera_steady
        camera = camera_steady.load_path(a.camera)
    total = int(max(cands["frame"].max(), players["frame"].max())) + 1
    detection_merge.merge_and_link([(cands.to_dict("records"), players.to_dict("records"))], total, P["raw"],
                                   frame_w=frame_w, frame_h=a.frame_height, camera=camera, fps=fps)
    transform.interpolate_and_transform(P["raw"], a.matrix, P["match"])
    events = None
    if a.video:
        import point_finder
        events = point_finder.run(cands, players, np.load(a.matrix), a.video, fps, camera, a.marked_at, a.workers,
                                  doubles=a.match_type == "doubles", looks=a.looks and dict(np.load(a.looks)), path_to=os.path.join(a.out_dir, "ball_path.npy"))
    if events is not None:
        import point_watcher
        balls = camera_steady.steady(cands, *camera, fps, frame_w, a.frame_height) if camera else cands
        events = events.merge(point_watcher.watch(events, point_watcher.Reader(
            a.video, balls, np.load(os.path.join(a.out_dir, "ball_path.npy")), np.load(a.matrix), fps, a.match_type == "doubles", camera)),
            on="rally_id", how="left")
        if a.whisper:
            import score_calls
            events = score_calls.add(events, score_calls.listen(a.video, a.whisper), fps)
        events.to_csv(P["events"], index=False)
        classified = resolved = shot_type.classify_shot_types(events)
    else:                                # no usable camera: the older 2D step
        analysis.run_analysis(P["match"], output_path=P["events"], frame_height=a.frame_height)
        classified = shot_type.classify_shot_types(pd.read_csv(P["events"]))
        labels, _ = player_identity.compute_rally_near_far_labels(pd.read_csv(P["match"]), classified)
        resolved = player_identity.relabel_events_to_near_far(classified, labels)
    resolved.to_csv(P["resolved"], index=False)
    swaps = None
    if a.video and not ("swapped" in resolved and resolved.swapped.notna().any()):
        import player_appearance
        seen = pd.read_csv(P["match"])
        on_court = player_appearance.people_on_court(seen, np.load(a.matrix))
        if camera:                       # shirts are cut out of the video itself
            seen = camera_steady.steady(seen, *camera, fps, frame_w, a.frame_height, undo=True)
        swaps = player_appearance.rally_end_swaps(a.video, seen, resolved, on_court)
    outcomes = rally_outcomes.rally_outcomes(resolved, fps=a.fps or config.TRACKER_FRAME_RATE, end_swaps=swaps)
    per_point = scoring.by_player(outcomes, swaps)
    stable_labels = {int(r.rally_id): {"near": r.near_player, "far": r.far_player} for r in per_point.itertuples()}
    stable = scoring.in_player_terms(resolved, stable_labels, ["player_side"])
    stable.to_csv(P["stable"], index=False)
    report.generate_report(P["stable"], player_csv=None, json_path=P["rj"], summary_path=P["rt"],
                           outcomes=scoring.in_player_terms(outcomes, stable_labels, ["server", "winner", "loser"]))
    import json, player_profile
    names = dict(zip(player_profile.PLAYERS, [n.strip() for n in a.names.split(",")])) if a.names else {}
    profile = player_profile.build_profiles(resolved, pd.read_csv(P["match"]), names, swaps, fps=a.fps)
    with open(os.path.join(a.out_dir, "profile.json"), "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, default=str, allow_nan=False)

    print("\n=== PIPELINE HEALTH ===")
    print(f"events from:       {'3D ball flights' if events is not None else 'the older 2D step'}")
    print(f"rally outcomes:    {outcomes['reason'].value_counts().to_dict()}")
    print(f"points scored:     {per_point.point_winner.notna().sum()}/{len(per_point)}")
    print(f"shot types:        {shot_type.shot_type_summary(classified)['counts']}")
    if a.gt:
        import evaluate_events
        evaluate_events.print_summary("events vs " + os.path.basename(a.gt), evaluate_events.evaluate(P["stable"], a.gt))
    if a.gt_points:
        import evaluate_rally_outcomes
        evaluate_rally_outcomes.evaluate(P["resolved"], a.gt_points, fps=a.fps)
    print(f"\nReport: {P['rt']}")


if __name__ == "__main__":
    main()
