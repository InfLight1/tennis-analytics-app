"""Local tally for completed pilot trials. No names, network calls or video needed.

python Code/score_rollout.py uploads.csv filming.csv

uploads.csv: trial,group,result,video_seconds,elapsed_seconds
One row per attempted upload, including failures before a job ID was issued.
Use a stable trial ID across retries. Group is development or team. Result is
report, partial, error or timeout. Measure wall seconds from pressing Upload
(or stopping a recording) until the report opens. Include retries and queuing.
Use a nominal 3600-second recording for the hour test. Leave elapsed blank
for a failed upload. A partial report is not a complete success.

filming.csv: person,group,teammate,alone,started,seconds
One first attempt per person, pseudonymous unique IDs. Use yes/no for each
flag. Include unsuccessful attempts. Time setup through starting recording.
"""
import argparse
import csv
import math
from pathlib import Path


def trials(path, key):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for row in rows:
        name = row[key].strip().casefold()
        if not name or name in seen or row["group"] not in ("team", "development"):
            raise ValueError(f"Check group and unique {key} values")
        seen.add(name)
    return rows


def seconds(value):
    t = float(value)
    if not math.isfinite(t) or t <= 0:
        raise ValueError("Times must be finite, positive seconds")
    return t


def uploads(rows):
    complete = 0
    hours = []
    for r in rows:
        if r["result"] not in ("report", "partial", "error", "timeout"):
            raise ValueError("Finish recording all trial outcomes before scoring")
        ok = r["result"] == "report"
        complete += ok
        elapsed = seconds(r["elapsed_seconds"]) if ok else None
        if seconds(r["video_seconds"]) == 3600:
            hours.append(elapsed)
    fast = sum(t is not None and t < 1200 for t in hours)
    return {"completed": complete, "attempts": len(rows),
            "at_least_95_percent": 100*complete >= 95*len(rows) if rows else None,
            "hour_trials": len(hours), "under_20_minutes": fast,
            "every_hour_trial_under_20": fast == len(hours) if hours else None}


def filming(rows):
    eligible = success = 0
    for r in rows:
        if any(r[key] not in ("yes", "no") for key in ("teammate", "alone", "started")):
            raise ValueError("Confirm teammate, alone and started with yes or no")
        if r["teammate"] != "yes":
            continue
        eligible += 1
        success += r["alone"] == "yes" and r["started"] == "yes" and seconds(r["seconds"]) < 180
    return {"independent_starts_under_3_minutes": success, "teammates": eligible,
            "all_three": success == eligible if eligible >= 3 else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uploads")
    parser.add_argument("filming")
    args = parser.parse_args()
    attempts = trials(args.uploads, "trial")
    starts = trials(args.filming, "person")
    for group in ("development", "team"):
        print(group, uploads([r for r in attempts if r["group"] == group]))
        print(group, filming([r for r in starts if r["group"] == group]))
