"""Find the first pull of each half and write the game clock that render.py burns into the video.

The clock counts up from each half's first pull and keeps running between points: it shows real time since the
pull, so it jumps forward where the breaks between points were cut out.

  - Pull: both teams stand on their goal lines, then one line empties at speed and within seconds so does the
    other (the receivers move up as the disc comes down). A line that empties and refills (a false start, a
    walk-out) is not a pull.
  - Halftime: the longest break between play segments, if it is at least --min-halftime-s and at least twice as
    long as any other break, with at least --min-half-s of play on either side. Between points the players
    stay on the field for a minute or two; at halftime they leave it for 5-10 minutes.
  - --halves 1 (games without halves) or 2 skips the guess; --pulls gives the pull times by hand.

Writes <video>_clock.json: {"halves": [{"label", "pull", "end"}], "chunks": {recording: offset}}, times in
seconds since the start of the game's first recording ("end": where that half's clock stops being shown).

    python game_clock.py "F:\\DCIM\\Camera01\\VID_20261105_123826_*.insv" --work ..\\output\\game_20261105_123826
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from auto_calibrate import duration
from detect import add_field_coords

LINE_M = 6.0  # metres either side of a goal line that count as standing on it


def line_counts(dets, L, W, ez):
    """Per second: people on the field, on the left goal line, on the right one."""
    d = dets[dets.field_y.between(2, W + 8) & dets.field_x.between(-5, L + 5)]
    d = d.assign(left=(d.field_x - ez).abs() < LINE_M, right=(d.field_x - (L - ez)).abs() < LINE_M)
    per = d.groupby("frame").agg(t=("time_s", "first"), n=("left", "size"), left=("left", "sum"),
                                 right=("right", "sum"))
    per = per.groupby(np.floor(per.t)).median()[["n", "left", "right"]]  # several frames per second: median
    per = per.reindex(np.arange(0, int(dets.time_s.max()) + 1), fill_value=0)
    per["mid"] = per.n - per.left - per.right
    return per


def find_pulls(per, min_line=4):
    """Pulls as (time s, side): the last second both lines were still full before one of them emptied for good.
    side is the pulling team's end ("left" = low field x): its line empties first, as the pullers run down while
    the receivers wait for the disc."""
    lined = ((per.left >= min_line) & (per.right >= min_line) & (per.mid <= 2)).values
    t = per.index.values
    pulls = []
    for i in range(4, len(t) - 16):
        if lined[i - 4:i + 1].sum() < 4:
            continue
        drops = {}
        for side, other in (("left", "right"), ("right", "left")):
            s, o = per[side].values, per[other].values
            if np.median(s[i - 4:i + 1]) < min_line:
                continue
            drop = np.nonzero(s[i + 1:i + 7] <= 1)[0]
            if not len(drop):
                continue
            j = i + 1 + drop[0]
            # stays empty (no false start), and the other line moves up too
            if (s[j:j + 10] <= 2).sum() >= 8 and o[j:j + 15].min() <= 1:
                # first to empty; on a tie, the line that is emptier a second later
                drops[side] = (j, s[j + 1] if j + 1 < len(s) else 0)
        if drops and (not pulls or t[i] - pulls[-1][0] > 30):
            pulls.append((float(t[i]), min(drops, key=drops.get)))
    return pulls


def parse_time(s):
    """Seconds from 's', 'm:ss' or 'h:mm:ss'."""
    v = 0.0
    for part in s.split(":"):
        v = v * 60 + float(part)
    return v


def halftime(segs, min_halftime_s, min_half_s):
    """Index of the segment after the halftime break, or None."""
    gaps = [(segs[i + 1][0] - segs[i][1], i + 1) for i in range(len(segs) - 1)]
    if not gaps:
        return None
    gaps.sort(reverse=True)
    g, k = gaps[0]
    second = gaps[1][0] if len(gaps) > 1 else 0
    if (g >= min_halftime_s and g >= 2 * second
            and segs[k - 1][1] - segs[0][0] >= min_half_s and segs[-1][1] - segs[k][0] >= min_half_s):
        return k
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", help="glob of the game's raw recordings (for their names and lengths)")
    p.add_argument("--work", required=True, help="the game's analysis directory")
    p.add_argument("--out", default=None, help="default: <work>/clock.json")
    p.add_argument("--fps", type=int, default=1, help="analysis frame rate")
    p.add_argument("--halves", choices=["auto", "1", "2"], default="auto")
    p.add_argument("--pulls", default=None,
                   help="comma-separated pull times instead of detecting them, in time since the start of the "
                        "first recording (s, m:ss or h:mm:ss); one per half")
    p.add_argument("--min-halftime-s", type=float, default=240.0)
    p.add_argument("--min-half-s", type=float, default=480.0)
    a = p.parse_args()

    sources = sorted(glob.glob(a.sources))
    if not sources:
        raise SystemExit(f"no recordings match {a.sources}")
    chunks, segs, pulls = {}, [], []
    offset = 0.0
    for src in sources:
        base = os.path.splitext(os.path.basename(src))[0]
        stem = os.path.join(a.work, f"{base}_{a.fps}fps")
        chunks[base] = round(offset, 3)
        with open(stem + "_dets_segments.json") as f:
            segs += [(s["start"] + offset, s["end"] + offset) for s in json.load(f)]
        if not a.pulls:
            with open(stem + ".calib.json") as f:
                fld = json.load(f)["field"]
            dets = add_field_coords(pd.read_csv(stem + "_dets.csv"), stem + ".calib.json")
            per = line_counts(dets, fld["length"], fld["width"], fld["endzone"])
            pulls += [t + offset for t, _ in find_pulls(per)]
        offset += duration(src)
    if not segs:
        raise SystemExit("no play segments")

    if a.pulls:
        starts = [(parse_time(x), "given") for x in a.pulls.split(",")]
    else:
        if a.halves == "auto":
            k = halftime(segs, a.min_halftime_s, a.min_half_s)
            firsts = [0] if k is None else [0, k]
        elif a.halves == "2":
            gaps = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]
            if not gaps:
                raise SystemExit("--halves 2, but there is only one play segment")
            firsts = [0, int(np.argmax(gaps)) + 1]
        else:
            firsts = [0]
        starts = []
        for n, k in enumerate(firsts):
            # the half's first pull: the first one seen after the previous half's last segment. Play detection can
            # start a minute or more after the first pull (a slow first point), so it isn't required around it.
            lo = -np.inf if n == 0 else segs[k - 1][1]
            hi = segs[firsts[n + 1] - 1][1] if n + 1 < len(firsts) else np.inf
            seen = [t for t in pulls if lo <= t < hi]
            # no lineup seen: play is detected ~3 s after the pull, segments start 8 s before that
            starts.append((seen[0], "lineup") if seen else (segs[k][0] + 5, "play start"))

    labels = ["1st half", "2nd half", "3rd", "4th"] if len(starts) > 1 else ["game"]
    halves = []
    for n, (t, how) in enumerate(starts):
        nxt = starts[n + 1][0] if n + 1 < len(starts) else None
        # stop showing this half's clock at its last segment, so a warm-up before the next pull shows none
        end = None if nxt is None else max([e for s, e in segs if e <= nxt] or [nxt])
        halves.append({"label": labels[min(n, len(labels) - 1)], "pull": round(t, 1), "end": end, "method": how})
    out = a.out or os.path.join(a.work, "clock.json")
    with open(out, "w") as f:
        json.dump({"halves": halves, "chunks": chunks, "pulls_seen": [round(t, 1) for t in pulls]}, f, indent=2)
    for h in halves:
        m, s = divmod(int(h["pull"]), 60)
        print(f"{h['label']}: pull at {m}:{s:02d} into the recording ({h['method']})"
              + ("  <-- no lineup seen: approximate" if h["method"] == "play start" else ""))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
