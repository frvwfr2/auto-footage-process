"""Find when a point is being played, from the detections of detect.py.

Per frame: n = people inside the field and their speeds, from matching each detection to the nearest one
a second earlier (in field metres). "Inside" is --inset metres in from the near sideline and ends, but up to
--far-margin metres *beyond* the far sideline: at 40+ m a fraction of a degree of camera tilt moves a
position by metres, and far-side play would otherwise be lost.
A frame looks like play when n is in [--min-players, --max-players] (handshakes, huddles and crowds are
many people) and the fastest players (90th percentile speed) are running: walking between points tops out
around 2.5 m/s, play always has someone sprinting; lineups are near standstill.
The per-frame decision is smoothed, short gaps are bridged, short segments dropped, and each
segment is padded so the pull and the score aren't clipped.

With --clock (game_clock.py's JSON, so a second pass once the pulls are known), short bursts of "play"
in the break before a pull are ignored: subs running on and the receiving team jogging to its end look like
play for a few seconds and would otherwise bridge the whole break into the video.

Writes <dets>_segments.json [{start, end}] (seconds in the recording) and <dets>_timeline.png.
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from detect import add_field_coords


def in_field(dets, L, W, inset, far_margin):
    return dets.field_x.between(inset, L - inset) & dets.field_y.between(inset, W + far_margin)


def frame_features(dets, L, W, inset, far_margin, fps, max_speed=10.0, lag_s=1.0):
    """Per-frame count inside the field, mean and 90th-percentile speed. Speed matches detections to those
    lag_s earlier: over a full second foot-point jitter (~0.25 m) is small next to real running."""
    d = dets[in_field(dets, L, W, inset, far_margin)]
    n_frames = int(dets.frame.max()) + 1
    n = d.groupby("frame").size().reindex(range(n_frames), fill_value=0).values
    speed = np.full(n_frames, np.nan)
    p90 = np.full(n_frames, np.nan)
    groups = {f: g[["field_x", "field_y"]].values for f, g in d.groupby("frame")}
    lag = max(1, int(round(lag_s * fps)))
    for f in range(lag, n_frames):
        a, b = groups.get(f - lag), groups.get(f)
        if a is None or b is None:
            continue
        D = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
        r, c = linear_sum_assignment(D)
        m = D[r, c]
        m = m[m < max_speed * lag / fps]
        if len(m) >= 3:
            speed[f] = np.mean(m) * fps / lag
            p90[f] = np.percentile(m, 90) * fps / lag
    t = np.arange(n_frames) / fps + dets.time_s.min() - dets.frame.min() / fps
    return pd.DataFrame({"t": t, "n": n, "speed": speed, "p90": p90})


def runs_of(flag):
    """[(first index, end index)) of each run of True."""
    out, s = [], None
    for i, on in enumerate(flag):
        if on and s is None:
            s = i
        if not on and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, len(flag)))
    return out


def drop_prepull_bursts(flag, t, pulls, burst_s):
    """Clear runs of play shorter than burst_s when a pull comes between them and the next longer run: they
    are in the break before that pull. A short run inside a point (no pull before the next play) is kept."""
    flag = flag.copy()
    rs = runs_of(flag)
    dropped = 0
    for k, (a, b) in enumerate(rs):
        if t[b - 1] - t[a] + 1 >= burst_s:
            continue
        nxt = next((t[c] for c, d in rs[k + 1:] if t[d - 1] - t[c] + 1 >= burst_s), np.inf)
        if any(t[b - 1] < p <= nxt + 5 for p in pulls):
            flag[a:b] = False
            dropped += 1
    return flag, dropped


def clock_pulls(clock_path, dets_csv):
    """Pull times in this recording's own seconds, from game_clock.py's JSON."""
    with open(clock_path) as f:
        clock = json.load(f)
    name = re.sub(r"_\d+fps_dets\.csv$", "", os.path.basename(dets_csv))
    off = clock.get("chunks", {}).get(name)
    if off is None:
        return []
    pulls = set(clock.get("pulls_seen", [])) | {h["pull"] for h in clock.get("halves", []) if h.get("pull")}
    return sorted(p - off for p in pulls)


def to_segments(flag, t, min_gap, min_len, pad, t_end, pull_gap=0.0):
    segs = []
    start = None
    for i, on in enumerate(flag):
        if on and start is None:
            start = t[i]
        if not on and start is not None:
            segs.append([start, t[i]])
            start = None
    if start is not None:
        segs.append([start, t[-1]])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= min_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    # A pull is a short burst of sprinting, often followed by a slow walk-up of the disc before play gets
    # going: join a short run to the next segment if that starts within pull_gap.
    joined = []
    i = 0
    while i < len(merged):
        s = list(merged[i])
        while (i + 1 < len(merged) and s[1] - s[0] < min_len
               and merged[i + 1][0] - s[1] <= pull_gap):
            i += 1
            s[1] = merged[i][1]
        joined.append(s)
        i += 1
    merged = joined
    out = []
    for s, e in merged:
        if e - s >= min_len:
            out.append([max(t[0], s - pad[0]), min(t_end, e + pad[1])])
    final = []
    for s in out:  # padding can create overlaps
        if final and s[0] <= final[-1][1]:
            final[-1][1] = max(final[-1][1], s[1])
        else:
            final.append(s)
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dets_csv")
    p.add_argument("--calib", required=True)
    p.add_argument("--inset", type=float, default=2.0, help="metres in from the near sideline and the ends")
    p.add_argument("--far-margin", type=float, default=8.0, help="metres beyond the far sideline still inside")
    p.add_argument("--min-players", type=int, default=6)
    p.add_argument("--max-players", type=int, default=24,
                   help="more people than this inside the field = not a point (huddles, line changes, crowds)")
    # Thresholds are relative to the recording's own fast moments (95th percentile of the smoothed 90th-percentile
    # speed while 6-20 people are on the field), because metres are only as good as the calibration: on a sloped
    # field the whole speed scale can be off by a third. Fractions measured on recordings that matched the video
    # (absolute 3.4 / 2.9 m/s there).
    p.add_argument("--start-frac", type=float, default=0.54, help="play starts at this fraction of the reference speed")
    p.add_argument("--min-frac", type=float, default=0.46, help="play continues above this fraction")
    p.add_argument("--start-sprint", type=float, default=None, help="absolute start threshold (m/s) instead")
    p.add_argument("--min-sprint", type=float, default=None, help="absolute continue threshold (m/s) instead")
    p.add_argument("--smooth-s", type=float, default=6.0)
    p.add_argument("--min-gap-s", type=float, default=50.0,
                   help="bridge pauses shorter than this. Slow stretches inside a point (working the disc near the "
                        "goal line, fouls, injuries) last up to ~45 s; breaks between points 60 s+ (measured on "
                        "116 gaps from 8 games)")
    p.add_argument("--min-len-s", type=float, default=20.0, help="drop segments shorter than this")
    p.add_argument("--pull-gap-s", type=float, default=30.0,
                   help="a short sprint burst (the pull) joins play that starts within this many seconds")
    p.add_argument("--pad-before-s", type=float, default=8.0)
    p.add_argument("--pad-after-s", type=float, default=5.0)
    p.add_argument("--clock", default=None,
                   help="game_clock.py's JSON: ignore short bursts of play in the break before each pull")
    p.add_argument("--burst-s", type=float, default=10.0,
                   help="with --clock: runs of play shorter than this before a pull are subs/jogging, not play")
    a = p.parse_args()

    with open(a.calib) as f:
        fld = json.load(f)["field"]
    dets = add_field_coords(pd.read_csv(a.dets_csv), a.calib)
    fps = 1 / np.median(np.diff(np.unique(dets.time_s)))
    feat = frame_features(dets, fld["length"], fld["width"], a.inset, a.far_margin, fps)
    k = max(1, int(a.smooth_s * fps))
    feat["n_s"] = feat.n.rolling(k, center=True, min_periods=1).median()
    feat["speed_s"] = feat.speed.rolling(k, center=True, min_periods=1).mean()
    feat["p90_s"] = feat.p90.rolling(k, center=True, min_periods=1).mean()
    # Hysteresis: a run of play must start with a clear sprint (every point starts with the pull) and
    # continues while the fastest players stay above --min-sprint. A few players jogging back after a
    # score can then not start a new run that gets bridged onto the point.
    crowd_ok = feat.n_s.between(a.min_players, a.max_players).values
    p90 = feat.p90_s.values
    ref = np.nanpercentile(p90[crowd_ok], 95) if crowd_ok.any() else np.nan
    if a.start_sprint is None:
        a.start_sprint = round(float(a.start_frac * ref), 2)
    if a.min_sprint is None:
        a.min_sprint = round(float(a.min_frac * ref), 2)
    print(f"sprint reference {ref:.2f} m/s -> play starts >= {a.start_sprint}, continues >= {a.min_sprint}")
    play = np.zeros(len(feat), bool)
    on = False
    for i in range(len(feat)):
        if on:
            on = crowd_ok[i] and p90[i] >= a.min_sprint
        else:
            on = crowd_ok[i] and p90[i] >= a.start_sprint
        play[i] = on
    # A run's start is detected at the first sprint; extend it back over the run-up above --min-sprint.
    for i in range(len(feat) - 2, -1, -1):
        if play[i + 1] and not play[i] and crowd_ok[i] and p90[i] >= a.min_sprint:
            play[i] = True
    if a.clock:
        pulls = clock_pulls(a.clock, a.dets_csv)
        play, dropped = drop_prepull_bursts(play, feat.t.values, pulls, a.burst_s)
        print(f"{len(pulls)} pulls from the clock: ignored {dropped} short bursts in breaks before a pull")
    feat["play"] = play

    segs = to_segments(feat.play.values, feat.t.values, a.min_gap_s, a.min_len_s,
                       (a.pad_before_s, a.pad_after_s), feat.t.values[-1], a.pull_gap_s)
    stem = a.dets_csv.rsplit(".", 1)[0]
    with open(stem + "_segments.json", "w") as f:
        json.dump([{"start": round(s, 2), "end": round(e, 2)} for s, e in segs], f, indent=2)
    feat.to_csv(stem + "_features.csv", index=False)
    total = sum(e - s for s, e in segs)
    print(f"{len(segs)} play segments, {total / 60:.1f} min of {(feat.t.values[-1] - feat.t.values[0]) / 60:.1f} min")
    for s, e in segs:
        print(f"  {s:8.1f} - {e:8.1f} s  ({e - s:5.1f} s)")
    plot(feat, segs, a, stem + "_timeline.png")


def plot(feat, segs, a, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(14, 4.5), sharex=True)
    panels = [(ax[0], feat.n_s, f"people inside field (play band {a.min_players}-{a.max_players})",
               (a.min_players, a.max_players)),
              (ax[1], feat.p90_s, f"90th-percentile speed, m/s (play starts >= {a.start_sprint}, "
                                  f"continues >= {a.min_sprint})", (a.min_sprint, a.start_sprint))]
    for axis, y, title, lines in panels:
        for s, e in segs:
            axis.axvspan(s, e, color="#3b6ea8", alpha=0.12, lw=0)
        axis.plot(feat.t, y, color="#3b6ea8", lw=1.4)
        for v in lines:
            axis.axhline(v, color="#888888", lw=0.8, ls="--")
        axis.set_title(title, loc="left", fontsize=10)
        axis.grid(alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    ax[1].set_xlabel("time in recording (s); shaded = detected play")
    plt.tight_layout()
    plt.savefig(path, dpi=90)


if __name__ == "__main__":
    main()
