"""Render play segments with a virtual camera that keeps the players in frame, then join them.

For each segment (find_play.py) the camera target is computed from detect.py's detections every analysis
frame: players inside the field (excluding a band along each sideline, where subs and spectators stand),
pooled over --pool-s seconds, framed by the 2nd-98th percentile of their view angles. The path is
smoothed offline (centred windows, so the camera anticipates rather than lags), then rendered straight
from the dual-fisheye source with ffmpeg's v360 (cylindrical projection: normal-looking when zoomed in,
still usable at 150 deg wide), steered per output frame via sendcmd. The camera stays level and frames
vertically with an off-axis shift, so the horizon never bends or tilts.

With --clock (game_clock.py), each half's clock is burned into the top-left corner, counting up from its pull.

Writes <out_dir>/seg_NNN.mp4 per segment and the joined <out>.
"""
import argparse
import json
import os
import subprocess
from fractions import Fraction

import numpy as np
import pandas as pd

from detect import add_field_coords
from geometry import FieldMap
from stitch import find_ffmpeg


def source_rate(ffmpeg, path):
    """The source's video frame rate as ffprobe gives it, e.g. '30000/1001'."""
    ffprobe = os.path.join(os.path.dirname(ffmpeg), "ffprobe" + os.path.splitext(ffmpeg)[1])
    r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                        "-of", "default=nw=1:nk=1", path], capture_output=True, text=True, check=True)
    return r.stdout.strip()


def near_sideline(calib_path, L, n=201):
    """Field x (m), panorama yaw and pitch (degrees) of points along the near sideline."""
    fm = FieldMap.load(calib_path)
    x = np.linspace(0, L, n)
    yaw, pitch = fm.geo.pixel_to_angles(*fm.field_to_pixel(x, np.zeros(n)))
    return x, np.degrees(yaw), np.degrees(pitch)


def camera_targets(dets, t0, t1, L, W, a, sideline=None):
    """Per analysis frame in [t0, t1]: yaw centre, pitch centre, required h_fov (panorama degrees).
    With sideline (near_sideline): when players are within --sideline-near m of the near sideline, the stretch
    of sideline next to them is kept in frame too (sideline catches, out-of-bounds calls). Only then: the near
    sideline is steeply below the camera, and keeping it in frame while play is at the far end or a far corner
    makes the shot 2-3x wider than the players need."""
    d = dets[(dets.time_s >= t0 - a.pool_s) & (dets.time_s <= t1 + a.pool_s)]
    # Ignore the near sideline band (subs, spectators); allow a margin past the far sideline, where
    # positions are least accurate (see find_play.py --far-margin).
    d = d[d.field_x.between(-1, L + 1) & d.field_y.between(a.sideline_band, W + a.far_margin)]
    times = np.unique(dets.time_s[(dets.time_s >= t0) & (dets.time_s <= t1)])
    rows = []
    for t in times:
        w = d[(d.time_s - t).abs() <= a.pool_s / 2]
        if len(w) < 3:
            rows.append((t, np.nan, np.nan, np.nan, np.nan))
            continue
        yl, yr, pb = np.percentile(w.yaw_l, 2), np.percentile(w.yaw_r, 98), np.percentile(w.pitch_bot, 2)
        if sideline is not None:
            close = w[w.field_y <= a.sideline_near]
            if len(close):
                sx, syaw, spitch = sideline
                next_to = (sx >= close.field_x.min() - 5) & (sx <= close.field_x.max() + 5)
                # Only reach down to it: widening sideways to the stretch's ends would, for a player close to
                # the camera, add tens of degrees (5 m of sideline at 5 m away spans ~50 deg).
                if next_to.any():
                    pb = min(pb, spitch[next_to & (syaw >= yl) & (syaw <= yr)].min(initial=pb))
        rows.append((t, yl, yr, np.percentile(w.pitch_top, 98), pb))
    g = pd.DataFrame(rows, columns=["t", "yl", "yr", "pt", "pb"]).set_index("t")
    g = g.interpolate(limit_direction="both")
    if g.isna().all().all():  # nothing detected: look at the middle of the field
        g[:] = [-60, 60, 0, -25]
    return g


def vertical_tans(top_pitch, bottom_pitch, a):
    """tan of the depression angles the frame's top and bottom edges must reach (down = positive).
    The bottom is capped at --max-depression: players right under the camera may be cut off at the
    bottom rather than turning every shot into mostly grass."""
    t_top = np.tan(np.radians(-np.asarray(top_pitch) - a.top_margin))
    t_bot = np.tan(np.radians(np.minimum(-np.asarray(bottom_pitch) + a.bottom_margin, a.max_depression)))
    return t_top, t_bot


def frame_params(yl, yr, t_top, t_bot, a, aspect):
    """Camera (yaw centre, h_fov, v_offset) that frames yaw range [yl, yr] and depressions [t_top, t_bot].
    With a level camera and v360's off-axis shift, output row r in [-1, 1] looks at depression
        tan(d) = T*r + o*sqrt(1 + T^2 r^2),   T = tan(v_fov/2), o = v_offset,
    so the frame spans tan(d_bottom) - tan(d_top) = 2T, and o positions the top edge."""
    span = yr - yl
    h_from_v = np.degrees((t_bot - t_top) / aspect)  # square pixels: T = aspect * h_rad / 2
    hfov = np.clip(np.maximum(span * (1 + 2 * a.pad_frac) + 2 * a.pad_deg, h_from_v), a.min_fov, a.max_fov)
    return (yl + yr) / 2, hfov


def v_offset_for(hfov, t_top, t_bot, aspect, top_share):
    """Off-axis shift placing the needed band [t_top, t_bot] in the frame. A wide 16:9 frame usually spans
    more vertically than needed; --slack-above of that spare room goes above the players, the rest below."""
    T = aspect * np.radians(hfov) / 2
    slack = np.maximum(2 * T - (t_bot - t_top), 0)
    edge = t_top - top_share * slack
    return np.clip((edge + T) / np.sqrt(1 + T ** 2), -1, 1)


def plan_shots(g, a, aspect):
    """Split the segment into fixed shots by dynamic programming over the analysis frames.

    A shot over frames [i, j) holds one framing covering every target in that interval. Cost of a shot =
    its h_fov x duration (wider = less detail) + --cut-penalty; shots last --min-shot-s..--max-shot-s.
    Because each shot's framing includes what happens later in it, the camera is already pointing at
    the new area when the shot starts."""
    t = g.index.values
    fps_in = 1 / np.median(np.diff(t)) if len(t) > 1 else 4
    n = len(t)
    t_top, t_bot = vertical_tans(g.pt.values, g.pb.values, a)
    yl, yr = g.yl.values, g.yr.values
    lo = max(1, int(round(a.min_shot_s * fps_in)))
    hi = max(lo, int(round(a.max_shot_s * fps_in)))
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    prev = np.zeros(n + 1, int)
    for j in range(1, n + 1):
        mn_l, mx_r, mn_top, mx_bot = np.inf, -np.inf, np.inf, -np.inf
        for i in range(j - 1, max(-1, j - hi - 1), -1):
            mn_l, mx_r = min(mn_l, yl[i]), max(mx_r, yr[i])
            mn_top, mx_bot = min(mn_top, t_top[i]), max(mx_bot, t_bot[i])
            length = j - i
            if length < lo and i > 0:
                continue  # too short (only the first shot may be short, when the segment is)
            _, hfov = frame_params(mn_l, mx_r, mn_top, mx_bot, a, aspect)
            c = best[i] + a.cut_penalty + hfov * length / fps_in
            if c < best[j]:
                best[j], prev[j] = c, i
    bounds = []
    j = n
    while j > 0:
        bounds.append((prev[j], j))
        j = prev[j]
    shots = []
    for i, j in reversed(bounds):
        sl = slice(i, j)
        top, bot = t_top[sl].min(), t_bot[sl].max()
        yaw, hfov = frame_params(yl[sl].min(), yr[sl].max(), top, bot, a, aspect)
        shots.append((t[i], yaw, hfov, v_offset_for(hfov, top, bot, aspect, a.slack_above)))
    return shots


def shots_path(shots, t0, t1, fps_out, a):
    """Per-output-frame camera: hold each shot, snap to the next over --transition-s, eased, finishing as
    the next shot starts."""
    times = np.arange(t0, t1, 1 / fps_out)
    starts = np.array([s[0] for s in shots])
    vals = np.array([s[1:] for s in shots])
    out = np.empty((len(times), 3))
    for k, tt in enumerate(times):
        idx = max(0, np.searchsorted(starts, tt, side="right") - 1)
        cur = vals[idx]
        if idx + 1 < len(shots) and tt > starts[idx + 1] - a.transition_s:
            u = (tt - (starts[idx + 1] - a.transition_s)) / a.transition_s
            u = u * u * (3 - 2 * u)  # smoothstep ease in/out
            cur = cur + (vals[idx + 1] - cur) * u
        out[k] = cur
    return pd.DataFrame(out, index=times, columns=["yaw", "hfov", "v_offset"])


def smooth_path(g, fps_in, a, aspect):
    def roll(s, sec, how):
        k = max(1, int(round(sec * fps_in)))
        r = s.rolling(k, center=True, min_periods=1)
        return getattr(r, how)()

    span = g.yr - g.yl
    pad = span * a.pad_frac + a.pad_deg
    yaw = (g.yl + g.yr) / 2
    # Vertical framing uses a level camera with v360's off-axis shift (v_offset) rather than tilting, so
    # the horizon and verticals stay straight. Each output row r in [-1, 1] then looks at depression
    #   tan(d) = T*r + o*sqrt(1 + T^2 r^2),   T = tan(v_fov/2), o = v_offset
    # so the frame spans tan(d_bottom) - tan(d_top) = 2T, and o positions the top edge.
    t_top, t_bot = vertical_tans(roll(g.pt, a.smooth_s * 2, "mean"), roll(g.pb, a.smooth_s * 2, "mean"), a)
    h_from_v = np.degrees((t_bot - t_top) / aspect)  # square pixels: T = aspect * h_rad / 2
    hfov = np.maximum(span + 2 * pad, h_from_v).clip(a.min_fov, a.max_fov)
    # Zoom out early and in late: rolling max first, then smooth.
    hfov = roll(roll(hfov, a.zoom_hold_s, "max"), a.smooth_s, "mean")
    yaw = roll(roll(yaw, a.smooth_s, "median"), a.smooth_s, "mean")
    return pd.DataFrame({"yaw": yaw, "hfov": hfov,
                         "v_offset": v_offset_for(hfov, t_top, t_bot, aspect, a.slack_above)})


def write_sendcmd(path, cam, t0, dur, fps_out, aspect, yaw_offset, every=1):
    """A v360 command every `every` output frames (only when the view changed noticeably).
    Each command makes v360 rebuild its remap tables, roughly halving render speed at every=1."""
    t_out = np.arange(0, dur, 1 / fps_out)
    src_t = cam.index.values - t0
    cols = {c: np.interp(t_out, src_t, cam[c].values) for c in cam}
    last = None
    lines = []
    for i, t in enumerate(t_out):
        if i % every:
            continue
        y = (cols["yaw"][i] + yaw_offset + 180) % 360 - 180
        h = cols["hfov"][i]
        o = cols["v_offset"][i]
        v = np.degrees(2 * np.arctan(aspect * np.radians(h) / 2))
        cur = np.array([y, h, o * 100])
        if last is not None and np.abs(cur - last).max() < 0.03:
            continue
        last = cur
        # v360's runtime yaw is a *relative* rotation; reset_rot first makes it absolute.
        lines.append(f"{t:.4f} v360 reset_rot 1, v360 yaw {y:.3f}, v360 h_fov {h:.3f}, "
                     f"v360 v_fov {v:.3f}, v360 v_offset {o:.4f};")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return cols, len(lines)


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, \
Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, \
MarginV, Encoding
Style: Clock,Segoe UI Semibold,{size},&H00ECEFF0,&H00ECEFF0,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,\
0,0,0,1
Style: Box,Segoe UI Semibold,{size},&H6E141516,&H6E141516,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,\
0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
INK = "&H00ECEFF0&"
DIM = "\\1a&H60&"  # labels (team names, half): ink at ~60%, so the numbers stand out
FULL = "\\1a&H00&"
OVERLAY_FONT = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "seguisb.ttf")


def ass_time(s):
    cs = int(round(s * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass_colour(hex_rgb):
    r, g, b = (int(hex_rgb[i:i + 2], 16) for i in (1, 3, 5))
    return f"&H00{b:02X}{g:02X}{r:02X}&"


def text_width(text, size):
    """Width in pixels of text in the overlay font at ASS font size `size` (libass sizes a font by its
    ascent + descent, not its em)."""
    from PIL import ImageFont
    probe = ImageFont.truetype(OVERLAY_FONT, 100)
    em = size * 100 / sum(probe.getmetrics())
    return ImageFont.truetype(OVERLAY_FONT, max(1, round(em))).getlength(text)


def rounded_rect(bx, by, r):
    """ASS drawing of a bx x by rectangle with corner radius r."""
    return (f"m {r} 0 l {bx - r} 0 b {bx} 0 {bx} 0 {bx} {r} l {bx} {by - r} b {bx} {by} {bx} {by} {bx - r} {by} "
            f"l {r} {by} b 0 {by} 0 {by} 0 {by - r} l 0 {r} b 0 0 0 0 {r} 0")


def scoreboard(score, t, size):
    """The score at game time t (game_score.py's JSON) as (ASS text, width in px): per team a thin
    shirt-colour bar, the name (dimmed) and the score, with a small disc after the team that received the
    first pull."""
    now = {"A": 0, "B": 0}
    for p in score["points"]:
        if p["goal"] <= t:
            now = p["score"]
    bw, bh, r = max(2, round(size * 0.16)), round(size * 0.7), round(size * 0.13)
    edge = max(1.0, round(size / 40, 1))
    parts, width = [], 0.0
    for k in ("A", "B"):
        team = score["teams"][k]
        # a thin light edge keeps a dark shirt colour visible on the dark box
        text = (f"{{\\p1{FULL}\\c{ass_colour(team['colour'])}\\bord{edge}\\3c&H00898781&}}"
                f"m 0 0 l {bw} 0 {bw} {bh} 0 {bh}{{\\p0\\c{INK}\\bord0{DIM}}}\\h{team['name']}")
        width += bw + text_width(f" {team['name']}", size)
        if team["received_first"]:
            text += f"\\h{{\\p1\\pbo-{round(size * 0.22)}}}m 0 {r} b 0 0 {2 * r} 0 {2 * r} {r} b {2 * r} {2 * r} 0 {2 * r} 0 {r}{{\\p0}}"
            width += text_width(" ", size) + 2 * r
        parts.append(f"{text}{{{FULL}}}\\h{now[k]}")
        width += text_width(f" {now[k]}", size)
    return "\\h\\h\\h".join(parts), width + text_width("   ", size)


def write_clock(path, clock, offset, t0, t1, w, h, score=None):
    """An ASS subtitle file showing the running game clock over this segment (times relative to t0).
    The clock counts real time since the half's pull, so it keeps running through the cut-out breaks.
    With score (game_score.py), the score goes on the same row before the clock, on one translucent box."""
    halves = clock["halves"]
    size, margin = round(h * 0.03), round(h * 0.03)
    padx, pady = round(size * 0.45), round(size * 0.18)
    rule = (max(2, round(size * 0.05)), round(size * 0.8))  # divider between score and clock
    sep = f"\\h\\h{{\\p1\\1a&H90&}}m 0 0 l {rule[0]} 0 {rule[0]} {rule[1]} 0 {rule[1]}{{\\p0}}\\h\\h"
    sep_w = rule[0] + text_width("    ", size)
    lines = []
    for half in halves:
        pull = half["pull"] - offset
        end = np.inf if half["end"] is None else half["end"] - offset
        lo, hi = max(t0, pull), min(t1, end)
        k = int(np.floor(lo - pull))
        label = half["label"].split()[0] if len(halves) > 1 else ""  # "2nd half" -> "2nd"
        prefix = f"{{{DIM}}}{label}{{{FULL}}}\\h\\h" if label else f"{{{FULL}}}"
        width = text_width(f"{label}  88:88" if label else "88:88", size)  # widest clock: the box stays put
        while hi > lo and pull + k < hi:
            m, s = divmod(k, 60)
            text, bw = f"{prefix}{m}:{s:02d}", width
            if score:
                board, sw = scoreboard(score, half["pull"] + k, size)
                text, bw = board + sep + text, sw + sep_w + width
            a, b = ass_time(max(lo, pull + k) - t0), ass_time(min(hi, pull + k + 1) - t0)
            bx, by = round(bw + 2 * padx), round(size * 1.02 + 2 * pady)
            lines.append(f"Dialogue: 0,{a},{b},Box,,0,0,0,,{{\\pos({margin},{margin})\\p1}}"
                         f"{rounded_rect(bx, by, round(by * 0.22))}{{\\p0}}")
            lines.append(f"Dialogue: 1,{a},{b},Clock,,0,0,0,,{{\\pos({margin + padx},{margin + pady})}}{text}")
            k += 1
    with open(path, "w", encoding="utf-8") as f:
        f.write(ASS_HEADER.format(w=w, h=h, size=size))
        f.write("\n".join(lines) + "\n")
    return len(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="the recording the calibration's clip was made from: raw .insv, or the SDK "
                                  "equirectangular stitch (the calibration's geometry says which)")
    p.add_argument("dets_csv")
    p.add_argument("segments_json")
    p.add_argument("--calib", required=True)
    p.add_argument("--out", required=True, help="final joined video")
    # 4K: a typical 110-160 deg shot spans 2100-3100 px of the 6912 px stitch, more than 1080p holds, and
    # YouTube streams 4K uploads at a much higher bitrate. --width 1920 --height 1080 renders faster.
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--height", type=int, default=2160)
    p.add_argument("--fps", default=None,
                   help="output frame rate, e.g. 24 or 30000/1001 (default: the source's, 29.97 for Insta360 8K)")
    p.add_argument("--sideline-band", type=float, default=0.5,
                   help="metres inside the near sideline ignored (subs and bags stand 0.5-2 m outside it)")
    p.add_argument("--far-margin", type=float, default=8.0, help="metres beyond the far sideline still framed")
    p.add_argument("--pool-s", type=float, default=2.0)
    p.add_argument("--smooth-s", type=float, default=2.5)
    p.add_argument("--zoom-hold-s", type=float, default=3.0)
    p.add_argument("--pad-frac", type=float, default=0.08)
    p.add_argument("--pad-deg", type=float, default=4.0)
    p.add_argument("--min-fov", type=float, default=35)
    p.add_argument("--max-fov", type=float, default=160)
    p.add_argument("--camera", choices=["shots", "smooth"], default="shots",
                   help="shots: hold framings and snap between them; smooth: continuous following")
    p.add_argument("--cut-penalty", type=float, default=400,
                   help="shots: cost of one camera move, in degrees*seconds of extra width; higher = fewer moves")
    p.add_argument("--min-shot-s", type=float, default=4.0, help="shots: shortest hold")
    p.add_argument("--max-shot-s", type=float, default=30.0, help="shots: longest hold")
    p.add_argument("--transition-s", type=float, default=0.3, help="shots: duration of the snap between holds")
    p.add_argument("--top-margin", type=float, default=6.0, help="degrees of view above the highest head")
    p.add_argument("--slack-above", type=float, default=0.35,
                   help="share of spare vertical room placed above the players (rest goes below)")
    p.add_argument("--bottom-margin", type=float, default=2.0, help="degrees of view below the lowest feet")
    p.add_argument("--max-depression", type=float, default=50.0,
                   help="never frame lower than this many degrees below the horizon (the near sideline in front "
                        "of a camera ~4 m behind it is ~50 deg down)")
    p.add_argument("--max-seconds", type=float, default=None, help="render only the first N s of each segment (previews)")
    p.add_argument("--segments", default=None, help="comma-separated segment indices to render (default all)")
    p.add_argument("--cq", type=int, default=20, help="NVENC constant quality (lower = better, bigger)")
    p.add_argument("--cmd-every", type=int, default=1,
                   help="update the camera every N frames (2-3 renders faster; pans get slightly steppy)")
    p.add_argument("--show-sideline", action=argparse.BooleanOptionalAction, default=True,
                   help="keep the near sideline next to players near it in frame (down to --max-depression)")
    p.add_argument("--sideline-near", type=float, default=5.0,
                   help="with --show-sideline: players within this many metres of the near sideline bring it in frame")
    p.add_argument("--clock", default=None, help="game_clock.py's JSON: burn in the game clock")
    p.add_argument("--score", default=None, help="game_score.py's JSON: the score, on the clock's row")
    p.add_argument("--clock-offset", type=float, default=None,
                   help="start of this recording in the clock's time (default: looked up by the source's name)")
    a = p.parse_args()
    ffmpeg = find_ffmpeg()
    # Keep the exact rate as text for ffmpeg (30000/1001) and as a number for the camera path.
    rate = a.fps or source_rate(ffmpeg, a.source)
    a.fps = float(Fraction(rate))

    with open(a.calib) as f:
        calib = json.load(f)
    fld = calib["field"]
    # Source projection: panorama yaw + the stitch's yaw = direction in the source.
    geom = calib["geometry"]
    yaw_offset = geom.get("yaw", 180)
    if geom.get("input", "dfisheye") == "dfisheye":
        src = f"[0:v:0][0:v:1]hstack,fps={rate}"
        v360_in = f"dfisheye:cylindrical:ih_fov={geom.get('fov', 200)}:iv_fov={geom.get('fov', 200)}"
    else:
        src = f"[0:v:0]fps={rate}"
        v360_in = "e:cylindrical"
    with open(a.segments_json) as f:
        segs = json.load(f)
    dets = add_field_coords(pd.read_csv(a.dets_csv), a.calib)
    sideline = near_sideline(a.calib, fld["length"]) if a.show_sideline else None
    fps_in = 1 / np.median(np.diff(np.unique(dets.time_s)))
    aspect = a.height / a.width
    out_dir = os.path.splitext(a.out)[0] + "_segments"
    os.makedirs(out_dir, exist_ok=True)
    which = range(len(segs)) if not a.segments else [int(s) for s in a.segments.split(",")]
    clock = None
    if a.clock:
        with open(a.clock) as f:
            clock = json.load(f)
        if a.clock_offset is None:  # the SDK stitch is <recording>_sdk.mp4
            name = os.path.splitext(os.path.basename(a.source))[0].removesuffix("_sdk")
            a.clock_offset = clock["chunks"][name]
    score = None
    if a.score:
        with open(a.score) as f:
            score = json.load(f)

    parts = []
    for i in which:
        t0, t1 = segs[i]["start"], segs[i]["end"]
        if a.max_seconds:
            t1 = min(t1, t0 + a.max_seconds)
        g = camera_targets(dets, t0, t1, fld["length"], fld["width"], a, sideline)
        if a.camera == "shots":
            shots = plan_shots(g, a, aspect)
            cam = shots_path(shots, t0, t1, a.fps, a)
            print(f"segment {i}: {len(shots)} shots, mean hold {(t1 - t0) / len(shots):.1f} s", flush=True)
        else:
            cam = smooth_path(g, fps_in, a, aspect)
        cmd_file = f"seg_{i:03d}.cmd"
        cols, n_cmd = write_sendcmd(os.path.join(out_dir, cmd_file), cam, t0, t1 - t0, a.fps, aspect,
                                    yaw_offset, a.cmd_every)
        y0 = (cols["yaw"][0] + yaw_offset + 180) % 360 - 180
        h0 = cols["hfov"][0]
        v0 = np.degrees(2 * np.arctan(aspect * np.radians(h0) / 2))
        part = f"seg_{i:03d}.mp4"
        overlay = ""
        if clock and write_clock(os.path.join(out_dir, f"seg_{i:03d}.ass"), clock, a.clock_offset, t0, t1,
                                 a.width, a.height, score):
            overlay = f",subtitles=seg_{i:03d}.ass"
        flt = (f"{src},sendcmd=f={cmd_file},v360={v360_in}"
               f":yaw={y0:.3f}:h_fov={h0:.3f}:v_fov={v0:.3f}:v_offset={cols['v_offset'][0]:.4f}"
               f":w={a.width}:h={a.height}{overlay}[out]")
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-stats", "-y", "-hwaccel", "cuda",
               "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", os.path.abspath(a.source),
               "-filter_complex", flt, "-map", "[out]", "-map", "0:a?",
               "-c:v", "h264_nvenc", "-preset", "p5", "-profile:v", "high", "-cq", str(a.cq),
               "-c:a", "aac", "-b:a", "160k", part]
        print(f"segment {i}: {t0:.1f}-{t1:.1f} s, fov {cam.hfov.min():.0f}-{cam.hfov.max():.0f} deg, "
              f"{n_cmd} camera updates", flush=True)
        subprocess.run(cmd, check=True, cwd=out_dir)  # cwd: sendcmd paths can't contain Windows drive colons
        parts.append(part)

    with open(os.path.join(out_dir, "concat.txt"), "w") as f:
        f.write("".join(f"file '{p}'\n" for p in parts))
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", "concat.txt", "-c", "copy", os.path.abspath(a.out)], check=True, cwd=out_dir)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
