"""One list of reserved sources for training, grading and final evaluation."""
from pathlib import Path
import re

DEVELOPMENT = ("YI9KjALM9q8", "JReOUveKesY", "VmAJb-1wqdE",
               "lGhyuHr3yek", "mAZ0_2fYReU",   # scoreboard matches for tuning: night, day round robin (3 courts, cut _s1.._s3)
               "lTyVR5LnRr8", "JjTnY3O61Jw", "y5mLcMDKhA")   # doubles with a scoreboard for tuning: day, day, indoor
EXAM_LIGHT = {"b0zYvD-8PjY": "day",                            # a vlog (camera moves, talking head): for the ball, not for points
              "FCoNsT2hgeY": "evening", "mzwn-XM7fS8": "night",
              "KzFiUhCXeZU": "day", "pW4225TgwH8": "day",    # KzFi indoor (lit hall), pW42 clay
              "kuFXRUjkfTE": "day", "YCRwTk-vIWs": "evening",   # kuFX 720p: reserved, not scored (app takes 1080p/4K)
              "6yZtZLDnrpA": "indoor",                         # 4K indoor mixed doubles, scoreboard; points 1-91 used for tuning,
                                                               # 92-182 scored once (Dec 22)
              "Zi5lvqmDCoM": "day",
              "5fTw6ytQS60": "day", "7xlUkHCd-gU": "day", "aICPp4iQeTY": "day", "bls_gnuo6bQ": "indoor", "Nt-0qipdSfk": "indoor"}   # doubles
# Point winners read from the on-screen scoreboard (no hand labels): Training/scoreboard_truth.py
SCOREBOARD = {"lGhyuHr3yek": "dev", "mAZ0_2fYReU_s1": "dev", "mAZ0_2fYReU_s2": "dev", "mAZ0_2fYReU_s3": "dev",
              "YCRwTk-vIWs": "exam", "6yZtZLDnrpA": "exam",
              "lTyVR5LnRr8": "dev", "JjTnY3O61Jw": "dev", "y5mLcMDKhA": "dev",      # doubles, split fixed before any scoring
              "5fTw6ytQS60": "exam", "7xlUkHCd-gU": "exam", "bls_gnuo6bQ": "exam", "Nt-0qipdSfk": "exam",
              "aICPp4iQeTY": "exam",                                # doubles, board kept by a person, added Dec 29
              "VmAJb-1wqdE": "dev", "Zi5lvqmDCoM_s1": "exam",  # VmAJb: scored once Dec 22, then used for tuning
              # ball training videos that show a score: fine for tuning the point rules, not for judging a ball model
              "hjDXclS8FCo": "dev", "mqlqrA7Vk7Q": "dev", "XD7pOGqj5AI": "dev",    # day singles, night singles, day doubles
              "oKb5BrB7vNg": "dev", "YI9KjALM9q8": "dev",                          # singles, added Dec 26 (scored once, then tuning)
              "lUI09mQGEdA": "dev", "5lNqTW9qFqs": "dev", "JReOUveKesY": "dev"}    # doubles, the same
# Uncut matches with the rests, ball pick-ups and walking left in (Training/uncut_videos), split fixed before any scoring (Dec 27):
UNCUT = {"XQ0P5aH3Kes": "dev", "swv1gRRUvMQ": "dev", "ZXs7vniJpKI": "dev", "Xb0Y4lmUQIk": "exam", "585n41Iksh0": "dev",  # singles
         "TCiGekz3NIA": "dev", "vYhlvjCenpM": "dev", "zTlspiz7vRg": "exam", "vwCpyqR7FtY": "exam",                       # doubles
         "bgrEcxcKY9w": "exam", "mC3Bi_PkJp0": "exam", "UOIqirrhdAU": "exam", "hrkOeFn2WcA": "exam", "G591pjmYlV4": "exam",      # the fair test of Dec 29, singles
         "f-p4e0gFAbc": "exam", "RjArlX0clok": "exam", "YSJCoAgrVcQ": "exam", "va15GyyLm7s": "exam", "VD2lGVUdaoA": "exam",      # and doubles
         "iyczs3jqKec": "dev", "etUS9dev46Y": "dev", "kLTY9Z1RKzE": "dev",                             # singles, added Dec 31
         "0u5BRSudJtI": "dev", "alF6O0f2bQQ": "dev", "faUO_tKt0-Y": "dev", "REWcyfgALq8": "dev",      # doubles, the same
         "B0oW0iWp_3M": "dev",                                       # doubles, added Jan 1
         "XS-0uLS-6T8": "dev", "VUU4yyIl064": "dev", "JHUURyOR69U": "dev", "bV6nfOtSyaM": "dev", "V5lBBy626Y4": "dev"}   # singles, the same
# the second hour of matches above whose first 50 minutes are used, added Jan 2:
SECOND_HALVES = ["REWcyfgALq8", "alF6O0f2bQQ", "faUO_tKt0-Y", "B0oW0iWp_3M", "iyczs3jqKec", "vYhlvjCenpM",
                 "JHUURyOR69U", "etUS9dev46Y", "TCiGekz3NIA", "VUU4yyIl064", "0u5BRSudJtI"]
UNCUT |= {f"{vid}_s2": UNCUT[vid] for vid in SECOND_HALVES}
SCOREBOARD |= UNCUT
RESERVED = DEVELOPMENT + tuple(EXAM_LIGHT) + tuple(UNCUT)


def training_video(vid):
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) or vid.casefold() in {v.casefold() for v in RESERVED}:
        raise ValueError(f"{vid!r} is reserved or not a full training video ID")
    return vid


def check_names(paths):
    """Catches prefixed crops and oversampled repeats as well as original names."""
    for path in paths:
        if any(vid.casefold() in Path(path).name.casefold() for vid in RESERVED):
            raise ValueError(f"Reserved source in training data: {path}")


def audit(dataset):
    """Check both splits by source name, without opening any exam footage."""
    for split in ("train", "valid"):
        images = list((Path(dataset) / split / "images").glob("*.*"))
        if not images:
            raise ValueError(f"Missing images in {dataset}/{split}")
        check_names(images)
        check_names((Path(dataset) / split / "labels").glob("*.txt"))
        print(f"{dataset}/{split}: {len(images)} images, no reserved IDs in filenames")


if __name__ == "__main__":
    import sys
    for folder in sys.argv[1:] or sorted(Path("Training/datasets").glob("ball_*")):
        audit(folder)
