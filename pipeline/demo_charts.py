"""Showcase chart of a whole game: people on the field and how fast the fastest players move, with the stretches
kept as play shaded. Reads find_play.py's <dets>_features.csv and _segments.json for each chunk, in order.

    python demo_charts.py game\\*_1fps_dets.csv --title "Ultimate 2026-10-29 12:45" --out game_timeline.png
"""
import argparse
import glob
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THEMES = {
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781", grid="#2c2c2a",
                 axis="#383835", series="#3987e5", band="#f0efec", band_alpha=0.07),
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9",
                  axis="#c3c2b7", series="#2a78d6", band="#2a78d6", band_alpha=0.08),
}


def load(dets_paths):
    feats, segs, offset = [], [], 0.0
    for p in dets_paths:
        stem = p.rsplit(".", 1)[0]
        f = pd.read_csv(stem + "_features.csv")
        with open(stem + "_segments.json") as fh:
            s = json.load(fh)
        f["t"] += offset
        feats.append(f)
        segs += [(x["start"] + offset, x["end"] + offset) for x in s]
        offset = f.t.iloc[-1] + 1
    return pd.concat(feats, ignore_index=True), segs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dets", nargs="+", help="the game's chunk detection CSVs (globs allowed), in order")
    p.add_argument("--title", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--theme", choices=THEMES, default="dark")
    a = p.parse_args()
    c = THEMES[a.theme]
    paths = sorted(q for g in a.dets for q in glob.glob(g))
    f, segs = load(paths)
    f = f.iloc[10:-10]  # the smoothing windows run off the ends
    m = f.t / 60
    kept = sum(e - s for s, e in segs) / 60
    total = (f.t.iloc[-1] - f.t.iloc[0]) / 60

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 13, "text.color": c["ink"],
                         "axes.labelcolor": c["ink2"], "xtick.color": c["muted"], "ytick.color": c["muted"]})
    fig, ax = plt.subplots(2, 1, figsize=(16, 7.6), sharex=True, facecolor=c["surface"],
                           gridspec_kw={"hspace": 0.35})
    panels = [(ax[0], f.n_s, "People on the field", (0, max(26, f.n_s.max() + 2))),
              (ax[1], f.p90_s, "How fast the fastest players are moving (m/s)", (0, 8))]
    for axis, y, label, ylim in panels:
        axis.set_facecolor(c["surface"])
        for s, e in segs:
            axis.axvspan(s / 60, e / 60, color=c["band"], alpha=c["band_alpha"], lw=0)
        axis.plot(m, y, color=c["series"], lw=2, solid_capstyle="round")
        axis.set_ylim(*ylim)
        axis.set_xlim(m.iloc[0], m.iloc[-1])
        axis.grid(axis="y", color=c["grid"], lw=1)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(c["axis"])
        axis.tick_params(length=0)
        axis.set_title(label, loc="left", fontsize=15, color=c["ink"], pad=10)
    ax[1].set_xlabel("minutes into the recording")
    # Name the shading once, on the first band wide enough to hold the label.
    s, e = max(segs, key=lambda x: x[1] - x[0])
    ax[0].text((s + e) / 120, ax[0].get_ylim()[1] * 0.93, "kept as play", ha="center", va="top", fontsize=12,
               color=c["ink2"])
    # Label the longest stretch with (almost) nobody on the field, e.g. halftime.
    empty = (f.n_s < 3).astype(int).values
    runs = np.flatnonzero(np.diff(np.r_[0, empty, 0]))
    if len(runs):
        i = np.argmax(runs[1::2] - runs[::2])
        r0, r1 = runs[2 * i], runs[2 * i + 1] - 1
        if r1 - r0 >= 120:
            ax[0].text((m.iloc[r0] + m.iloc[r1]) / 2, 2.5, "field empty\n(halftime)", ha="center", va="bottom",
                       fontsize=12, color=c["ink2"])
    fig.text(0.125, 0.985, a.title, fontsize=20, fontweight="bold", va="top", color=c["ink"])
    fig.text(0.125, 0.935, f"{kept:.0f} of {total:.0f} minutes detected as play, in {len(segs)} stretches. "
             "Between points the players stay on the field but stop running, so the speed drops.",
             fontsize=13, va="top", color=c["ink2"])
    fig.subplots_adjust(top=0.84, bottom=0.09, left=0.125, right=0.975)
    fig.savefig(a.out, dpi=150, facecolor=c["surface"])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
