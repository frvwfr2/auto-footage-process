"""Render a top-down field view video from a tracks CSV (needs field_x/field_y columns),
and print per-player distance and top speed.
"""
import argparse
import collections
import json

import cv2
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tracks_csv")
    p.add_argument("--calib", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--ppm", type=float, default=10, help="pixels per metre")
    p.add_argument("--trail", type=float, default=2.0, help="trail length (s)")
    p.add_argument("--fps", type=float, default=24)
    p.add_argument("--min-track-s", type=float, default=1.0, help="hide tracks shorter than this")
    p.add_argument("--max-speed", type=float, default=12.0, help="m/s; faster steps are treated as noise in stats")
    p.add_argument("--inset", type=float, default=2.0,
                   help="a track is in play if it spends --in-play of its time this far inside the lines")
    p.add_argument("--in-play", type=float, default=0.5,
                   help="fraction of time inside; filters out subs/spectators standing on the sidelines (0 = keep all)")
    a = p.parse_args()

    with open(a.calib) as f:
        fld = json.load(f)["field"]
    L, W, ez = fld["length"], fld["width"], fld["endzone"]
    df = pd.read_csv(a.tracks_csv)
    if "player_id" in df:  # linked identities from link_tracks.py (already in-play only)
        df = df[df.player_id > 0].assign(pid=lambda d: d.player_id)
    else:
        lengths = df.groupby("track_id").size()
        df = df[df.track_id.isin(lengths[lengths >= a.min_track_s * a.fps].index)]
        d = a.inset
        inside = df.field_x.between(d, L - d) & df.field_y.between(d, W - d)
        frac = inside.groupby(df.track_id).mean()
        df = df[df.track_id.isin(frac[frac >= a.in_play].index)].assign(pid=lambda d: d.track_id)
    if "team" not in df:
        df["team"] = -1
    per_frame = df.groupby("frame").size()
    print(f"{df.pid.nunique()} players/tracks, per frame: median {per_frame.median():.0f}, "
          f"range {per_frame.min()}-{per_frame.max()}")

    # Smooth positions per player (foot points jitter with box size) for drawing and stats:
    # a median rejects single-frame jumps, the mean then smooths what's left.
    df = df.sort_values(["pid", "frame"])
    for col in ("field_x", "field_y"):
        df[col + "_s"] = df.groupby("pid")[col].transform(
            lambda s: s.rolling(int(a.fps / 2), center=True, min_periods=1).median()
                       .rolling(int(a.fps / 4), center=True, min_periods=1).mean())

    pad = 5
    S = a.ppm
    size = (int((L + 2 * pad) * S), int((W + 2 * pad) * S))
    to_px = lambda x, y: (int((x + pad) * S), int((W - y + pad) * S))  # near sideline at bottom

    base = np.full((size[1], size[0], 3), (60, 120, 60), np.uint8)
    cv2.rectangle(base, to_px(0, W), to_px(L, 0), (255, 255, 255), 2)
    for x in (ez, L - ez):
        cv2.line(base, to_px(x, W), to_px(x, 0), (255, 255, 255), 1)

    out = a.out or a.tracks_csv.rsplit(".", 1)[0] + "_topdown.mp4"
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, size)
    by_frame = df.groupby("frame")
    trail = collections.defaultdict(lambda: collections.deque(maxlen=int(a.trail * a.fps)))
    last_seen = {}
    rng = np.random.default_rng(0)
    colors = collections.defaultdict(lambda: tuple(int(c) for c in rng.integers(80, 255, 3)))
    team_fill = {0: (245, 245, 245), 1: (20, 20, 20)}
    for fi in range(int(df.frame.max()) + 1):
        img = base.copy()
        if fi in by_frame.groups:
            for r in by_frame.get_group(fi).itertuples():
                pt = to_px(r.field_x_s, r.field_y_s)
                if fi - last_seen.get(r.pid, fi) > a.fps / 2:  # don't draw trails across gaps
                    trail[r.pid].clear()
                last_seen[r.pid] = fi
                trail[r.pid].append(pt)
                col = colors[r.pid]
                fill = team_fill.get(r.team, col)
                cv2.polylines(img, [np.array(trail[r.pid], np.int32)], False, col, 1)
                cv2.circle(img, pt, 6, fill, -1)
                cv2.circle(img, pt, 6, col, 2)
                cv2.putText(img, str(r.pid), (pt[0] + 7, pt[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, fill, 1)
        cv2.putText(img, f"{fi / a.fps:6.1f}s", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        writer.write(img)
    writer.release()

    stats = []
    for pid, g in df.groupby("pid"):
        dx = np.diff(g.field_x_s.values)
        dy = np.diff(g.field_y_s.values)
        dt = np.diff(g.frame.values) / a.fps
        step = np.hypot(dx, dy)
        speed = step / np.maximum(dt, 1e-9)
        ok = (dt <= 0.5) & (speed <= a.max_speed)  # ignore tracking gaps and physically impossible jumps
        speed = pd.Series(np.where(ok, speed, np.nan)).rolling(int(a.fps / 2), min_periods=1).mean()
        stats.append((pid, g.team.iloc[0], len(g) / a.fps, step[ok].sum(), np.nanmax(speed) if len(speed) else 0))
    st = pd.DataFrame(stats, columns=["player_id", "team", "seconds", "distance_m", "top_speed_mps"]).round(1)
    st.to_csv(a.tracks_csv.rsplit(".", 1)[0] + "_stats.csv", index=False)
    print(st.sort_values("seconds", ascending=False).head(20).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
