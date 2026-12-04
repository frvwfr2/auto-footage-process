"""Showcase video for a tracked clip: the panorama with boxes, foot rings and field lines, alongside a live top-down
map of the players and a stats panel.

Needs the outputs of track.py -> teams.py -> link_tracks.py (player_id, team, repaired field_x/field_y):

    python demo_video.py clip.mp4 clip_tracks.csv --calib clip.calib.json --out clip_demo.mp4
    python demo_video.py clip.mp4 clip_tracks.csv --calib clip.calib.json --layout pano   # panorama only

Team 0 (first --colors of teams.py) is drawn blue, team 1 orange.
"""
import argparse
import collections
import json
import subprocess

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from geometry import FieldMap
from stitch import find_ffmpeg

OUT_W, OUT_H = 3840, 2160
HEADER = 110
SURFACE = (25, 26, 26)  # BGR of #1a1a19
INK, INK2, MUTED = "#f0efec", "#c3c2b7", "#898781"
TEAM_HEX = {0: "#3987e5", 1: "#d95926"}
TEAM_BGR = {t: tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for t, h in TEAM_HEX.items()}
OTHER_BGR = (160, 160, 160)
FONT = r"C:\Windows\Fonts\segoeui.ttf"
FONT_BOLD = r"C:\Windows\Fonts\seguisb.ttf"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def on_field(x, y, L, W, near=1.5, ends=2.0, far=6.0):
    """Inside the lines, with room past the far sideline (far-side positions are the least accurate). People
    standing on the near sideline or behind the ends are subs and spectators."""
    return (x >= -ends) & (x <= L + ends) & (y >= -near) & (y <= W + far)


def smooth_tracks(df, fps):
    """Smoothed field position and speed per player; foot points jitter with the box."""
    df = df[df.player_id > 0].sort_values(["player_id", "frame"]).copy()
    k = max(1, int(fps))
    # Far-side feet are a few pixels per metre, so smooth over a full second before differentiating.
    for col in ("field_x", "field_y"):
        df[col + "_s"] = df.groupby("player_id")[col].transform(
            lambda s: s.rolling(k, center=True, min_periods=1).median().rolling(k, center=True, min_periods=1).mean())

    def vel(g):
        t = g.frame.values / fps
        if len(g) < 3:
            return pd.DataFrame({"vx": 0.0, "vy": 0.0}, index=g.index)
        vx = np.gradient(g.field_x_s.values, t)
        vy = np.gradient(g.field_y_s.values, t)
        out = pd.DataFrame({"vx": vx, "vy": vy}, index=g.index).rolling(k, center=True, min_periods=1).mean()
        sp = np.hypot(out.vx, out.vy)
        return out.where(sp <= 8.0)  # faster than a sprinter: a tracking glitch, not a player

    v = pd.concat([vel(g) for _, g in df.groupby("player_id")])
    df[["vx", "vy"]] = v
    df["speed"] = np.hypot(df.vx, df.vy)
    df[["vx", "vy", "speed"]] = df[["vx", "vy", "speed"]].fillna(0.0)
    df["glitch"] = df.speed == 0.0
    return df


def field_polylines(fm, L, W, ez, step=0.5):
    """Pixel polylines of the field outline and endzone lines."""
    def line(x0, y0, x1, y1):
        n = int(np.hypot(x1 - x0, y1 - y0) / step) + 2
        u, v = fm.field_to_pixel(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        return np.stack([u, v], -1).astype(np.int32)
    outline = [line(0, 0, L, 0), line(L, 0, L, W), line(L, W, 0, W), line(0, W, 0, 0)]
    return outline, [line(ez, 0, ez, W), line(L - ez, 0, L - ez, W)]


def foot_ring(fm, x, y, r=0.7, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u, v = fm.field_to_pixel(x + r * np.cos(a), y + r * np.sin(a))
    return np.stack([u, v], -1).astype(np.int32)


def blend(dst, overlay, mask_img, alpha):
    m = mask_img.astype(bool)
    dst[m] = (dst[m] * (1 - alpha) + overlay[m] * alpha).astype(np.uint8)


class TopDown:
    def __init__(self, L, W, ez, ppm, pad=4.0):
        self.L, self.W, self.ppm, self.pad = L, W, ppm, pad
        self.size = (int((L + 2 * pad) * ppm), int((W + 2 * pad) * ppm))
        base = np.full((self.size[1], self.size[0], 3), (52, 92, 58), np.uint8)
        for x0, x1 in ((0, ez), (L - ez, L)):
            cv2.rectangle(base, self.px(x0, W), self.px(x1, 0), (44, 80, 50), -1)
        cv2.rectangle(base, self.px(0, W), self.px(L, 0), (235, 238, 240), 3, cv2.LINE_AA)
        for x in (ez, L - ez):
            cv2.line(base, self.px(x, W), self.px(x, 0), (235, 238, 240), 2, cv2.LINE_AA)
        for x in (ez + 18.288, L - ez - 18.288):  # brick marks
            cv2.drawMarker(base, self.px(x, W / 2), (235, 238, 240), cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
        self.base = base

    def px(self, x, y):
        return int((x + self.pad) * self.ppm), int((self.W - y + self.pad) * self.ppm)  # near sideline at bottom


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("tracks_csv")
    p.add_argument("--calib", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--layout", choices=["combined", "pano"], default="combined")
    p.add_argument("--crop", type=int, nargs=4, default=[600, 430, 4300, 1382], metavar=("X0", "Y0", "X1", "Y1"),
                   help="part of the panorama to show (pixels)")
    p.add_argument("--title", default="Ultimate frisbee · automatic player tracking from one 360° camera")
    p.add_argument("--team-names", nargs=2, default=["White shirts", "Dark shirts"])
    p.add_argument("--trail-s", type=float, default=2.0)
    p.add_argument("--still", default=None, help="also save this frame number as <out>.png")
    a = p.parse_args()

    with open(a.calib) as f:
        fld = json.load(f)["field"]
    L, W, ez = fld["length"], fld["width"], fld["endzone"]
    fm = FieldMap.load(a.calib)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    df = pd.read_csv(a.tracks_csv)
    sm = smooth_tracks(df, fps)
    sm["on_field"] = on_field(sm.field_x_s, sm.field_y_s, L, W)
    df["on_field"] = on_field(df.field_x, df.field_y, L, W)
    by_frame = dict(tuple(df.groupby("frame")))
    sm_by_frame = dict(tuple(sm.groupby("frame")))
    outline, ez_lines = field_polylines(fm, L, W, ez)

    x0, y0, x1, y1 = a.crop
    pano_h = int(round((y1 - y0) * OUT_W / (x1 - x0))) // 2 * 2
    scale = OUT_W / (x1 - x0)
    if a.layout == "pano":
        out_w, out_h, pano_y = OUT_W, pano_h, 0
    else:
        out_w, out_h, pano_y = OUT_W, OUT_H, HEADER
        bottom_y = HEADER + pano_h
        bottom_h = OUT_H - bottom_y
        ppm = (bottom_h - 60) / (W + 8)
        td = TopDown(L, W, ez, ppm)
        td_x, td_y = 60, bottom_y + (bottom_h - td.size[1]) // 2
        panel_x = td_x + td.size[0] + 80
        # Per-frame stats for the panel: players on the field and the fastest of them.
        counts = sm[sm.on_field].groupby(["frame", "team"]).size().unstack(fill_value=0)
        fastest = sm[~sm.glitch & sm.on_field].groupby("frame").speed.max().rolling(int(fps), center=True, min_periods=1).median()
        spark = fastest.reindex(range(n_frames)).interpolate().bfill().ffill().values

    out = a.out or a.video.rsplit(".", 1)[0] + ("_demo.mp4" if a.layout == "combined" else "_overlay.mp4")
    enc = subprocess.Popen([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                            "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
                            "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "21",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    trails = collections.defaultdict(lambda: collections.deque(maxlen=int(a.trail_s * fps)))
    last_seen = {}
    f_tag, f_title, f_label, f_big, f_small = font(26, True), font(52, True), font(40), font(150, True), font(34)
    f_td = font(int(ppm * 0.95), True) if a.layout == "combined" else None

    for fi in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        texts = []  # (xy, text, font, fill, anchor) drawn with PIL after the shapes

        # --- panorama: field lines, boxes, foot rings ---
        ov = frame.copy()
        mask = np.zeros(frame.shape[:2], np.uint8)
        for pl in outline + ez_lines:
            cv2.polylines(ov, [pl], False, (240, 240, 240), 4, cv2.LINE_AA)
            cv2.polylines(mask, [pl], False, 255, 4, cv2.LINE_AA)
        blend(frame, ov, mask, 0.75)
        rows = by_frame.get(fi)
        if rows is not None:
            ring_ov, ring_mask = frame.copy(), np.zeros(frame.shape[:2], np.uint8)
            for r in rows.itertuples():
                pid, team = getattr(r, "player_id", -1), getattr(r, "team", -1)
                p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
                if pid <= 0 or team not in TEAM_BGR or not r.on_field:
                    cv2.rectangle(frame, p1, p2, OTHER_BGR, 1, cv2.LINE_AA)
                    continue
                col = TEAM_BGR[team]
                cv2.rectangle(frame, p1, p2, col, 3, cv2.LINE_AA)
                ring = foot_ring(fm, r.field_x, r.field_y)
                cv2.fillPoly(ring_ov, [ring], col, cv2.LINE_AA)
                cv2.fillPoly(ring_mask, [ring], 255)
                cv2.polylines(frame, [ring], True, col, 2, cv2.LINE_AA)
                fu, fv = fm.field_to_pixel(r.field_x, r.field_y)
                cv2.circle(frame, (int(fu[0]), int(fv[0])), 4, (255, 255, 255), -1, cv2.LINE_AA)
                tag_xy = ((p1[0] + p2[0]) // 2, p1[1] - 6)
                texts.append(("tag", tag_xy, str(pid), TEAM_HEX[team]))
            blend(frame, ring_ov, ring_mask, 0.45)

        pano = frame[y0:y1, x0:x1]
        canvas = np.zeros((out_h, out_w, 3), np.uint8)
        canvas[:] = SURFACE
        canvas[pano_y:pano_y + pano_h] = cv2.resize(pano, (OUT_W, pano_h), interpolation=cv2.INTER_AREA)

        # --- top-down map ---
        if a.layout == "combined":
            img = td.base.copy()
            cur = sm_by_frame.get(fi)
            if cur is not None:
                for r in cur.itertuples():
                    if fi - last_seen.get(r.player_id, fi) > fps / 2:
                        trails[r.player_id].clear()
                    last_seen[r.player_id] = fi
                    trails[r.player_id].append(td.px(r.field_x_s, r.field_y_s))
                for r in cur[cur.on_field].itertuples():
                    col = TEAM_BGR.get(r.team, OTHER_BGR)
                    tr = np.array(trails[r.player_id], np.int32)
                    if len(tr) > 1:
                        cv2.polylines(img, [tr], False, col, 3, cv2.LINE_AA)
                for r in cur[~cur.on_field].itertuples():  # sideline: a small grey dot, no number
                    cv2.circle(img, td.px(r.field_x_s, r.field_y_s), int(ppm * 0.6), OTHER_BGR, -1, cv2.LINE_AA)
                for r in cur[cur.on_field].itertuples():
                    col = TEAM_BGR.get(r.team, OTHER_BGR)
                    c = td.px(r.field_x_s, r.field_y_s)
                    tip = td.px(r.field_x_s + r.vx * 0.7, r.field_y_s + r.vy * 0.7)
                    if r.speed > 1.0:
                        cv2.arrowedLine(img, c, tip, (240, 240, 240), 3, cv2.LINE_AA, tipLength=0.25)
                    rad = int(ppm * 1.0)
                    cv2.circle(img, c, rad + 3, SURFACE, -1, cv2.LINE_AA)
                    cv2.circle(img, c, rad, col, -1, cv2.LINE_AA)
                    texts.append(("td", (td_x + c[0], td_y + c[1]), str(r.player_id), None))
            canvas[td_y:td_y + td.size[1], td_x:td_x + td.size[0]] = img

            # sparkline of the fastest player over the clip, with a cursor
            sx, sy, sw, sh = panel_x, OUT_H - 420, OUT_W - panel_x - 80, 300
            cv2.line(canvas, (sx, sy + sh), (sx + sw, sy + sh), (53, 56, 56), 2)
            for v in (4, 8):
                yy = int(sy + sh - v / 10 * sh)
                cv2.line(canvas, (sx, yy), (sx + sw, yy), (42, 44, 44), 1)
                texts.append(("muted", (sx - 12, yy), f"{v}", None))
            xs = sx + np.arange(n_frames) / max(1, n_frames - 1) * sw
            ys = sy + sh - np.clip(spark, 0, 10) / 10 * sh
            pts = np.stack([xs, ys], -1).astype(np.int32)
            cv2.polylines(canvas, [pts[:fi + 1]], False, (236, 239, 240), 3, cv2.LINE_AA)
            cv2.polylines(canvas, [pts[fi:]], False, (90, 90, 88), 2, cv2.LINE_AA)
            cv2.circle(canvas, tuple(pts[fi]), 9, (236, 239, 240), -1, cv2.LINE_AA)

        # --- text ---
        pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for kind, xy, s, colr in texts:
            if kind == "tag":
                X, Y = (xy[0] - x0) * scale, (xy[1] - y0) * scale + pano_y
                if 0 <= X < OUT_W and pano_y <= Y < pano_y + pano_h:
                    bb = d.textbbox((X, Y), s, font=f_tag, anchor="mb")
                    d.rounded_rectangle((bb[0] - 8, bb[1] - 5, bb[2] + 8, bb[3] + 5), 6, fill=colr)
                    d.text((X, Y), s, font=f_tag, fill="#ffffff", anchor="mb")
            elif kind == "td":
                d.text(xy, s, font=f_td, fill="#ffffff", anchor="mm")
            elif kind == "muted":
                d.text(xy, s, font=f_small, fill=MUTED, anchor="rm")
        if a.layout == "combined":
            d.text((60, HEADER // 2), a.title, font=f_title, fill=INK, anchor="lm")
            d.text((OUT_W - 60, HEADER // 2), f"{fi / fps:4.1f} s", font=f_label, fill=INK2, anchor="rm")
            c = counts.loc[fi] if fi in counts.index else pd.Series(dtype=int)
            n0, n1 = int(c.get(0, 0)), int(c.get(1, 0))
            px, py = panel_x, bottom_y + 70
            d.text((px, py), "Players tracked on the field", font=f_label, fill=INK2)
            d.text((px, py + 50), f"{n0 + n1}", font=f_big, fill=INK)
            ly = py + 250
            for t, n in ((0, n0), (1, n1)):
                d.ellipse((px, ly + 8, px + 30, ly + 38), fill=TEAM_HEX[t])
                d.text((px + 46, ly), f"{a.team_names[t]}  {n}", font=f_label, fill=INK)
                ly += 60
            fx = px + 720
            d.text((fx, py), "Fastest player now", font=f_label, fill=INK2)
            v = spark[min(fi, len(spark) - 1)]
            d.text((fx, py + 50), f"{v:.1f}", font=f_big, fill=INK)
            vb = d.textbbox((fx, py + 50), f"{v:.1f}", font=f_big)
            d.text((vb[2] + 16, vb[3]), "m/s", font=f_label, fill=INK2, anchor="ls")
            d.text((fx, py + 250), f"{v * 3.6:.0f} km/h", font=f_label, fill=MUTED)
            d.text((panel_x, OUT_H - 480), "Fastest player over this clip, m/s", font=f_label, fill=INK2)
            d.text((panel_x, OUT_H - 90), "Map positions: each player's feet, projected onto the field.",
                   font=f_small, fill=MUTED)
        canvas = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

        enc.stdin.write(canvas.tobytes())
        if a.still is not None and fi == int(a.still):
            cv2.imwrite(out.rsplit(".", 1)[0] + ".png", canvas)
        if fi % 150 == 0:
            print(f"frame {fi}/{n_frames}", flush=True)
    enc.stdin.close()
    enc.wait()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
