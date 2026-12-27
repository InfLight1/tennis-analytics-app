"""Players changing ends: two outfits trade places. Run: python test_end_changes.py"""

import numpy as np
import pandas as pd

import config
import player_appearance as pa


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    black, maroon = np.array([15, 128, 128, 40, 126, 132.0]), np.array([45, 158, 134, 45, 128, 130.0])
    ends = np.array([0] * 7 + [1] * 12 + [0] * 9, bool)

    def seen(first, second, light=np.zeros(6), noise=3.0):
        """Colours at one end: `first` until the players change ends, then `second`; light: what the sun adds."""
        return np.where(ends[:, None], second, first) + light + rng.normal(0, noise, (len(ends), 6))

    near, far = seen(black, maroon), seen(maroon, black, light=np.array([25, 0, 8, 25, 0, 8]))
    check(pa.outfit_swaps(near, far) == ends.tolist(), "outfits trade places twice, the far end in the sun")
    odd_near, odd_far = near.copy(), far.copy()
    odd_near[0], odd_far[0] = near[10], far[10]
    check(pa.outfit_swaps(odd_near, odd_far) == ends.tolist(), "the first rally misread: the names of the whole match stay right")
    far[4:9] = np.nan
    check(pa.outfit_swaps(near, far) == ends.tolist(), "the far player hidden for a while")
    sun = np.array([30, 2, 10, 30, 2, 10.0])
    check(pa.outfit_swaps(seen(black, black + sun), seen(maroon, maroon + sun)) == [False] * len(ends),
          "the sun comes out at both ends: nobody changed ends")
    check(pa.outfit_swaps(seen(black, black), seen(black, black)) is None, "dressed alike: the outfits can't tell")
    check(pa.outfit_swaps(seen(black, black), seen(black + 0.65 * sun, black + 0.65 * sun)) is None,
          "dressed alike, one end in the sun (30, as measured in real matches): still cannot tell")

    # ---- doubles partners in different shirts -----------------------------
    court = np.zeros((1080, 1920, 3), np.uint8) + 90
    shirts = {"white and black": (235, 25), "both grey": (130, 130)}           # the same on average

    class Video:
        """every picture shows the four players of that rally: two at the near end, two at the far end"""
        def __init__(self, _): self.at = 0
        def set(self, _, f): self.at = f
        def grab(self): self.at += 1
        def release(self): pass

        def read(self):
            swapped, picture = ends[self.at // 100], court.copy()
            teams = [shirts["both grey"], shirts["white and black"]] if swapped else [shirts["white and black"], shirts["both grey"]]
            for team, y in zip(teams, (700, 200)):
                for shade, x in zip(team, (400, 1200)):
                    picture[y:y + 200, x:x + 80] = shade
            self.at += 1
            return True, picture

    rallies = pd.DataFrame([dict(rally_id=k, frame=100 * k + f) for k in range(len(ends)) for f in (0, 60)])
    people = pd.DataFrame([dict(frame=f, x1=x, y1=y, x2=x + 80, y2=y + 200, table_x=300 if y == 700 else config.TABLE_W - 300)
                           for f in range(100 * len(ends)) for y in (700, 200) for x in (400, 1200)])
    pa.cv2.VideoCapture, config.MATCH_TYPE = Video, "doubles"
    check(pa.rally_end_swaps("", people, rallies, people.index) == dict(enumerate(ends.tolist())),
          "a team in white and black against one in grey: found every change of ends")
    check(pa.rally_end_swaps("", people[:0], rallies, people.index[:0]) is None, "nobody seen in any rally: cannot tell")
    check(pa.outfit_swaps(near[:3], far[:3]) is None, "three rallies are too few to learn outfits")
    print("\nAll end-change checks passed.")
