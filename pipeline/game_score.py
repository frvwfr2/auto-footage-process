"""Work out the score point by point from where the teams stand, for the scoreboard.

Every point starts with a pull (game_clock.find_pulls: which goal line empties first = the pulling team's end).
The receivers attack the pulling team's end zone, and after a goal the scoring team pulls the next point from
the end zone it scored in. So the scoring end of each point tells who scored:
    scoring end == this point's pulling end  ->  the receivers scored (a hold), else the pullers (a break)
and the scorers pull the next point. The scoring end comes from, in order of trust:
  1. the end the next point is pulled from;
  2. check: which goal line was occupied longer in the 90 s before the next pull (the scorers are already at
     their end while the other team walks across) - a disagreement marks the point as unsure;
  3. last point of a half (no next pull): which end third held most players when play last stopped - unsure.

Teams: "A" pulled first, "B" received first (and pulls to start the second half). With --sdk (the stitched
recordings still exist), shirt colours are sampled from each lineup just before the pull and clustered into two
teams, which names them ("White", "Dark", ...) and says directly who pulled each point, so one wrong point
can't swap the teams for the rest of the half. --final "White=8,Dark=7" fills in points no one could be given.

Writes <video>_score.json: {"teams": {A: {name, colour, received_first}, B: ...}, "points": [{pull, pull_end,
pulled_by, scoring_end, scored_by, sure, goal, score}]}, times in seconds since the start of the first recording.

    python game_score.py "F:\\DCIM\\Camera01\\VID_20261105_123826_*.insv" --work ..\\output\\game_20261105_123826 \\
        --clock ..\\output\\game_20261105_123826\\game_20261105_123826_clock.json --sdk
"""
import argparse
import glob
import json
import os
import subprocess

import cv2
import numpy as np
import pandas as pd

from detect import add_field_coords
from game_clock import LINE_M, find_pulls, line_counts
from stitch import find_ffmpeg


def game_seconds(sources, work, fps, clock):
    """Per second of game time: people per goal line and per field third, play flag. Plus the pulls, as
    (game time, pulling end, recording, time in the recording), and each recording's detections."""
    rows, pulls, dets = [], [], {}
    for src in sources:
        base = os.path.splitext(os.path.basename(src))[0]
        off = clock["chunks"][base]
        stem = os.path.join(work, f"{base}_{fps}fps")
        with open(stem + ".calib.json") as f:
            fld = json.load(f)["field"]
        L, W, ez = fld["length"], fld["width"], fld["endzone"]
        d = add_field_coords(pd.read_csv(stem + "_dets.csv"), stem + ".calib.json")
        dets[base] = d
        per = line_counts(d, L, W, ez)
        pulls += [(t + off, side, base, t) for t, side in find_pulls(per)]
        d = d[d.field_y.between(2, W + 8) & d.field_x.between(-5, L + 5)]
        sec = np.floor(d.time_s)
        per["near_left"] = (d.field_x < L / 3).groupby(sec).mean().reindex(per.index).values
        per["near_right"] = (d.field_x > 2 * L / 3).groupby(sec).mean().reindex(per.index).values
        feat = pd.read_csv(stem + "_dets_features.csv")
        per["play"] = feat.set_index(np.floor(feat.t).astype(int)).play.reindex(per.index).fillna(False).values
        rows.append(per.set_axis(np.round(per.index + off).astype(int)))
    per = pd.concat(rows)
    return per[~per.index.duplicated()], sorted(pulls), dets, (L, W, ez)


def occupied_longer(per, t0, t1):
    """The goal line with people on it (>= 4) for clearly more of [t0, t1], or None."""
    w = per.loc[t0:t1]
    share = {s: (w[s] >= 4).mean() for s in ("left", "right")}
    if len(w) < 20 or abs(share["left"] - share["right"]) < 0.1:
        return None
    return max(share, key=share.get)


def last_cluster(per, t0, t1):
    """The end third holding most players the last time the field was full (n >= 10) in [t0, t1], or None."""
    w = per.loc[t0:t1]
    full = w.index[w.n >= 10]
    if not len(full):
        return None
    w = w.loc[full[-1] - 15:full[-1]]
    left, right = w.near_left.mean(), w.near_right.mean()
    if max(left, right) < 0.5:
        return None
    return "left" if left > right else "right"


def goal_time(per, t0, t1):
    """The last second of play before a lull of 15 s or more in [t0, t1] (the goal, roughly)."""
    play = per.loc[t0:t1].play.values.astype(bool)
    idx = per.loc[t0:t1].index
    for i in np.nonzero(play)[0][::-1]:
        if not play[i + 1:i + 16].any() and i + 15 < len(play):
            return float(idx[i])
    return float(t1)


# --- shirt colours ---------------------------------------------------------------------------------------------

def band_frame(sdk, t, geom):
    """The analysis band of the SDK stitch at t seconds (the detections' pixel frame), BGR."""
    w, h = geom["crop_w"], geom["crop_h"]
    raw = subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", sdk,
                          "-frames:v", "1", "-vf", f"crop={w}:{h}:{geom['crop_x']}:{geom['crop_y']}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3) if len(raw) == w * h * 3 else None


def line_colours(img, boxes):
    """Median Lab colour of the shirts (upper body) of these boxes, or None if fewer than 3 usable."""
    cols = []
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        sub = img[int(y1 + 0.2 * bh):int(y1 + 0.5 * bh) + 1, int(x1 + 0.3 * bw):int(x2 - 0.3 * bw) + 1]
        if sub.size >= 3 * 6:
            cols.append(np.median(cv2.cvtColor(sub, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0))
    return np.median(cols, axis=0) if len(cols) >= 3 else None


def sample_lineups(pulls, dets, work, field, fps, before_s=2.0):
    """Per pull: (pulling line colour, receiving line colour), Lab, sampled before_s before the pull."""
    L, W, ez = field
    geoms, out = {}, []
    for t, side, base, tl in pulls:
        sdk = os.path.join(work, base + "_sdk.mp4")
        if base not in geoms:
            with open(os.path.join(work, f"{base}_{fps}fps.calib.json")) as f:
                geoms[base] = json.load(f)["geometry"]
        d = dets[base]
        d = d[(d.frame == int(round((tl - before_s) * fps))) & d.field_y.between(2, W + 8)]
        img = band_frame(sdk, tl - before_s, geoms[base]) if os.path.exists(sdk) and len(d) else None
        if img is None:
            out.append((None, None))
            continue
        lines = {s: d[(d.field_x - x).abs() < LINE_M] for s, x in (("left", ez), ("right", L - ez))}
        other = "right" if side == "left" else "left"
        out.append(tuple(line_colours(img, lines[s][["x1", "y1", "x2", "y2"]].values) for s in (side, other)))
    return out


def two_teams(samples):
    """Cluster the lineup colours into two teams. Returns (centres, per pull: puller team index or None)."""
    cols = np.array([c for pair in samples for c in pair if c is not None])
    if len(cols) < 6:
        return None, [None] * len(samples)
    centres = np.stack([cols[np.argmax(cols[:, 0])], cols[np.argmin(cols[:, 0])]]).astype(float)
    for _ in range(20):  # 2-means, seeded with the lightest and darkest lineup
        lab = np.argmin(((cols[:, None] - centres[None]) ** 2).sum(-1), 1)
        centres = np.stack([cols[lab == k].mean(0) if (lab == k).any() else centres[k] for k in (0, 1)])
    sep = np.linalg.norm(centres[0] - centres[1])
    who = []
    for pc, rc in samples:
        if pc is None or rc is None:
            who.append(None)
            continue
        # the pulling line must be clearly closer to one team and the receiving line to the other
        dp, dr = (np.linalg.norm(centres - c, axis=1) for c in (pc, rc))
        kp, kr = int(np.argmin(dp)), int(np.argmin(dr))
        ok = kp != kr and abs(dp[0] - dp[1]) > 0.25 * sep and abs(dr[0] - dr[1]) > 0.25 * sep
        who.append(kp if ok else None)
    return centres, who


def colour_name(lab):
    bgr = cv2.cvtColor(np.uint8([[np.clip(lab, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
    L, a, b = lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128
    chroma = np.hypot(a, b)
    if chroma < 18:  # white shirts measure ~65-70 on an overcast day
        name = "White" if L > 58 else ("Dark" if L < 40 else "Grey")
        if name == "White":
            return name, "#f0efec"
    else:
        hue = np.degrees(np.arctan2(b, a)) % 360
        name = next(n for lim, n in ((40, "Red"), (75, "Orange"), (105, "Yellow"), (170, "Green"), (290, "Blue"),
                                     (340, "Purple"), (361, "Red")) if hue < lim)
        if L < 35:
            name = "Dark"
    return name, "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0])


# --- the score -------------------------------------------------------------------------------------------------

def score_points(per, pulls, halves, t_end, colour_puller):
    """Points with who scored. colour_puller[i]: "A"/"B" from shirt colours, or None."""
    bounds = [(h["pull"] - 2, h["end"] if h["end"] is not None else t_end) for h in halves]
    points, score = [], {"A": 0, "B": 0}
    for n, (lo, hi) in enumerate(bounds):
        idx = [i for i, p in enumerate(pulls) if lo <= p[0] <= hi]
        puller = "A" if n == 0 else "B"  # the team that received to start the game pulls to start the 2nd half
        for k, i in enumerate(idx):
            t, side = pulls[i][:2]
            puller = colour_puller[i] or puller
            nxt = pulls[idx[k + 1]] if k + 1 < len(idx) else None
            recv = "B" if puller == "A" else "A"
            if nxt:
                end, check = nxt[1], occupied_longer(per, max(t + 20, nxt[0] - 90), nxt[0])
                who = recv if end == side else puller
                next_colour = colour_puller[idx[k + 1]]
                sure = check in (None, end) and next_colour in (None, who)
                why = "next pull"
                if check not in (None, end):
                    why += f"; but the {check} line was occupied longer"
                if next_colour not in (None, who):
                    who, why = next_colour, "shirt colours of the next pullers; the ends disagree"
                goal = goal_time(per, t + 10, nxt[0])
            else:
                end = last_cluster(per, t + 10, hi + 60)
                who = None if end is None else (recv if end == side else puller)
                sure, why = False, "last point of the half: where play stopped"
                goal = goal_time(per, t + 10, min(hi + 60, t_end))
            if who:
                score[who] += 1
            points.append({"pull": t, "half": n + 1, "pull_end": side, "pulled_by": puller, "scoring_end": end,
                           "scored_by": who, "sure": bool(sure and who), "why": why, "goal": goal,
                           "score": dict(score)})
            puller = who or recv
    return points


def apply_final(points, teams, final):
    """Give unscored points to the teams so the totals match --final ("White=8,Dark=7" or "A=8,B=7")."""
    want, unmatched = {}, []
    by_light = sorted(teams, key=lambda k: teams[k].get("lightness", 0))  # darker first
    for part in final.split(","):
        name, n = (s.strip() for s in part.split("="))
        key = next((k for k, t in teams.items() if name.lower() in (k.lower(), t["name"].lower())), None)
        if key is None and "lightness" in teams["A"]:  # "Dark"/"Light" also name the darker/lighter shirts
            key = {"dark": by_light[0], "light": by_light[1], "white": by_light[1]}.get(name.lower())
        if key is None:
            unmatched.append((name, int(n)))
        else:
            want[key] = int(n)
    rest = [k for k in ("A", "B") if k not in want]
    if len(unmatched) == 1 and len(rest) == 1:  # e.g. "Dark=8,other=6"
        want[rest[0]] = unmatched.pop()[1]
    if unmatched:
        return f"--final {final}: no team called {[u[0] for u in unmatched]} (teams: " \
               f"{[t['name'] for t in teams.values()]}); not applied"
    have = {k: sum(p["scored_by"] == k for p in points) for k in ("A", "B")}
    need = {k: want.get(k, have[k]) - have[k] for k in ("A", "B")}
    open_ = [p for p in points if p["scored_by"] is None]
    if min(need.values()) < 0 or sum(need.values()) != len(open_):
        return f"--final {final} doesn't fit: detected {have}, {len(open_)} point(s) without a scorer"
    for p in open_:
        p["scored_by"] = "A" if need["A"] > 0 else "B"
        need[p["scored_by"]] -= 1
        p["why"] += "; given by --final"
    score = {"A": 0, "B": 0}
    for p in points:
        if p["scored_by"]:
            score[p["scored_by"]] += 1
        p["score"] = dict(score)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", help="glob of the game's raw recordings")
    p.add_argument("--work", required=True)
    p.add_argument("--clock", required=True, help="game_clock.py's JSON (halves and recording offsets)")
    p.add_argument("--out", default=None, help="default: <clock>_score.json next to the clock")
    p.add_argument("--fps", type=int, default=1)
    p.add_argument("--sdk", action="store_true", help="sample shirt colours from <work>/<recording>_sdk.mp4")
    p.add_argument("--final", default=None,
                   help='known final score, e.g. "White=8,Dark=7"; "Dark"/"Light" also mean the darker/lighter '
                        'shirts, and one unknown name means the other team ("Dark=8,other=6")')
    a = p.parse_args()

    with open(a.clock) as f:
        clock = json.load(f)
    sources = sorted(glob.glob(a.sources))
    per, pulls, dets, field = game_seconds(sources, a.work, a.fps, clock)
    if not pulls:
        raise SystemExit("no pulls found")
    teams = {"A": {"name": "Team A", "colour": "#c3c2b7", "received_first": False},
             "B": {"name": "Team B", "colour": "#6b6a64", "received_first": True}}
    colour_puller = [None] * len(pulls)
    if a.sdk:
        centres, who = two_teams(sample_lineups(pulls, dets, a.work, field, a.fps))
        if centres is not None and who[0] is not None:
            # A = the team that pulled first
            order = {"A": who[0], "B": 1 - who[0]}
            colour_puller = [None if w is None else ("A" if w == order["A"] else "B") for w in who]
            for k in ("A", "B"):
                teams[k]["name"], teams[k]["colour"] = colour_name(centres[order[k]])
                teams[k]["lightness"] = round(float(centres[order[k]][0]) * 100 / 255, 1)
            if teams["A"]["name"] == teams["B"]["name"]:
                lighter = "A" if centres[order["A"]][0] > centres[order["B"]][0] else "B"
                teams[lighter]["name"], teams["B" if lighter == "A" else "A"]["name"] = "Light", "Dark"
            print(f"shirt colours: A {teams['A']['name']} {teams['A']['colour']}, B {teams['B']['name']} "
                  f"{teams['B']['colour']}; pullers identified at {sum(w is not None for w in who)} of "
                  f"{len(who)} pulls")
        else:
            print("shirt colours: no clear two-team split (or the first pull's lineup unreadable); using ends only")

    points = score_points(per, pulls, clock["halves"], float(per.index.max()), colour_puller)
    notes = []
    if a.final:
        msg = apply_final(points, teams, a.final)
        if msg:
            notes.append(msg)
    before = per.loc[:pulls[0][0] - 60].play.sum()
    if before > 60:
        notes.append(f"{before} s of play before the first pull seen: the game may have started before the "
                     "recording or the first pull was missed; early points are not counted")
    out = a.out or os.path.splitext(a.clock)[0].removesuffix("_clock") + "_score.json"
    with open(out, "w") as f:
        json.dump({"teams": teams, "points": points, "notes": notes}, f, indent=2)
    names = {k: t["name"] for k, t in teams.items()}
    halves = clock["halves"]
    for q in points:
        m, s = divmod(int(q["pull"] - halves[q["half"] - 1]["pull"]), 60)
        print(f"  half {q['half']} {m:2d}:{s:02d}  {names[q['pulled_by']]} pulls from the {q['pull_end']:5s} end -> "
              f"scored by {names.get(q['scored_by'], '?')}  {q['score']['A']}-{q['score']['B']}"
              + ("" if q["sure"] else f"   (unsure: {q['why']})"))
    for msg in notes:
        print("note:", msg)
    final = points[-1]["score"]
    print(f"final: {names['A']} {final['A']} - {final['B']} {names['B']} ({names['B']} received first); wrote {out}")


if __name__ == "__main__":
    main()
