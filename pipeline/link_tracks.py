"""Join fragmented player tracks into longer player identities, offline, in field coordinates.

A track that ends can be continued by a track of the same team that starts later (within --max-gap-s),
near where the first one was heading. Candidate links must be physically plausible
(distance <= --slack + --max-speed * gap); all ends and starts are matched at once by minimum total cost
(distance from the extrapolated position plus a per-second gap penalty), and chains of links become one
`player_id`. Needs the `team` column from teams.py.

Before linking, foot points are repaired: when a box is much shorter than the track's recent height
(legs hidden behind another player), the foot is placed one typical height below the box top, and
field_x/field_y are recomputed (originals kept as field_x_raw/field_y_raw).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from geometry import FieldMap


def repair_feet(df, fm, fps, ratio=0.85):
    df = df.sort_values(["track_id", "frame"])
    h = df.y2 - df.y1
    typical = h.groupby(df.track_id).transform(lambda s: s.rolling(int(fps), center=True, min_periods=1).median())
    short = (h < ratio * typical) & (df.team >= 0)
    foot_v = np.where(short, df.y1 + typical, df.y2)
    if "field_x_raw" not in df:
        df["field_x_raw"], df["field_y_raw"] = df.field_x, df.field_y
    fx, fy = fm.pixel_to_field(df.foot_x.values, foot_v)
    df["field_x"], df["field_y"] = np.round(fx, 2), np.round(fy, 2)
    return df.sort_index(), int(short.sum())


def endpoints(df, fps, k):
    """Per track: start/end frame, smoothed start/end position and end velocity."""
    out = {}
    for tid, g in df.groupby("track_id"):
        g = g.sort_values("frame")
        xy = g[["field_x", "field_y"]].values
        f = g.frame.values
        head, tail = xy[:k].mean(0), xy[-k:].mean(0)
        dt = (f[-1] - f[max(0, len(f) - 2 * k)]) / fps
        vel = (xy[-k:].mean(0) - xy[-2 * k:-k].mean(0)) / (dt / 2) if len(f) >= 2 * k and dt > 0 else np.zeros(2)
        out[tid] = dict(team=g.team.iloc[0], f0=f[0], f1=f[-1], start=head, end=tail, vel=vel)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tracks_csv")
    p.add_argument("--calib", required=True)
    p.add_argument("--fps", type=float, default=24)
    p.add_argument("--max-gap-s", type=float, default=5.0)
    p.add_argument("--max-speed", type=float, default=7.0, help="m/s; players rarely sustain more")
    p.add_argument("--slack", type=float, default=2.0, help="metres of position noise allowed")
    p.add_argument("--gap-cost", type=float, default=1.0, help="cost per second of gap, in metres")
    p.add_argument("--extrap-s", type=float, default=0.5, help="extrapolate end velocity at most this long")
    a = p.parse_args()

    df = pd.read_csv(a.tracks_csv)
    df = df.drop(columns=["player_id"], errors="ignore")
    df, n_fixed = repair_feet(df, FieldMap.load(a.calib), a.fps)
    print(f"repaired {n_fixed} occluded foot points")
    players = df[df.team >= 0]
    ep = endpoints(players, a.fps, k=max(2, int(a.fps / 4)))
    ids = list(ep)

    INF = 1e6
    cost = np.full((len(ids), len(ids)), INF)
    for i, ta in enumerate(ids):
        A = ep[ta]
        for j, tb in enumerate(ids):
            B = ep[tb]
            if A["team"] != B["team"] or B["f0"] <= A["f1"]:
                continue
            gap = (B["f0"] - A["f1"]) / a.fps
            if gap > a.max_gap_s:
                continue
            raw = np.linalg.norm(B["start"] - A["end"])
            if raw > a.slack + a.max_speed * gap:
                continue
            pred = A["end"] + A["vel"] * min(gap, a.extrap_s)
            cost[i, j] = min(raw, np.linalg.norm(B["start"] - pred)) + a.gap_cost * gap

    r, c = linear_sum_assignment(cost)
    nxt = {ids[i]: ids[j] for i, j in zip(r, c) if cost[i, j] < INF}
    has_prev = set(nxt.values())

    player = {}
    pid = 0
    for t in sorted(ids, key=lambda t: ep[t]["f0"]):
        if t in has_prev:
            continue
        pid += 1
        while t is not None:
            player[t] = pid
            t = nxt.get(t)

    df["player_id"] = df.track_id.map(player).fillna(-1).astype(int)
    df.to_csv(a.tracks_csv, index=False)

    p2 = df[df.player_id > 0]
    span = p2.groupby("player_id").frame.agg(lambda f: (f.max() - f.min() + 1) / a.fps)
    nframes = df.frame.max() + 1
    print(f"{len(ids)} tracks, {len(nxt)} links -> {pid} player identities")
    print(f"identities spanning >= 90% of the clip: {(span >= 0.9 * nframes / a.fps).sum()}, "
          f">= 50%: {(span >= 0.5 * nframes / a.fps).sum()}")
    for team, g in p2.groupby("team"):
        print(f"team {team}: {g.player_id.nunique()} identities")


if __name__ == "__main__":
    main()
