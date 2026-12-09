"""Put a roster card (both teams' players) at the start of a finished game video, in seconds.

Only the card is encoded (a few seconds of video matching the game video's format); it is then joined to the
front of the video by stream copy, so the game itself is not re-encoded.

The roster is a text file, one line per team, as "Team: name, name, ...". Mark captains with "(captain)" or
"(c)". Players are sorted by last name, captains first. An optional "Title:" line sets the card's title
(default "Ultimate YYYY-MM-DD" from the file name; --title overrides both):

    Title: Spring League Final
    White: Sam Ortiz, Alex Chen, Pat Rivera (captain), Morgan Hale
    Dark: Jordan Lee (captain), Casey Brooks, Riley Adams

Team header colours come from the game's scoreboard file (<video>_score.json, measured shirt colours) when the
team names match ("White", "Dark", ...); otherwise grey.

    python add_roster.py ..\\output\\game_X\\game_X.mp4 --roster ..\\output\\game_X\\roster.txt
    python add_roster.py ..\\output\\game_X\\game_X.mp4 --roster roster.txt --in-place
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

from stitch import find_ffmpeg

CAPTAIN = re.compile(r"\s*\((c|capt|captain)\)\s*$", re.IGNORECASE)
FONT_DIRS = [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"), "/usr/share/fonts/truetype/dejavu",
             "/Library/Fonts", "/System/Library/Fonts/Supplemental"]


def read_roster(path):
    """Returns (title or None, [(team, [(player, is_captain), ...]), ...])."""
    title, teams = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if ":" not in line:
                sys.exit(f"roster line without 'Team:' prefix: {line.strip()}")
            team, names = line.split(":", 1)
            if team.strip().lower() == "title":
                title = names.strip()
                continue
            players = []
            for n in names.split(","):
                n = n.strip()
                if n:
                    players.append((CAPTAIN.sub("", n).strip(), bool(CAPTAIN.search(n))))
            # Captains first, then by last name, then first name.
            players.sort(key=lambda p: (not p[1], p[0].split()[-1].lower(), p[0].lower()))
            teams.append((team.strip(), players))
    if not teams:
        sys.exit(f"no teams in {path}")
    return title, teams


def team_colours(teams, score_path):
    """Roster team name -> hex colour, from the scoreboard's measured shirt colours."""
    if not score_path or not os.path.exists(score_path):
        return {}
    with open(score_path) as f:
        st = list(json.load(f).get("teams", {}).values())
    out, used = {}, set()
    for name, _ in teams:
        for i, t in enumerate(st):
            if t.get("name", "").lower() == name.lower() and "colour" in t:
                out[name] = t["colour"]
                used.add(i)
    rest_r = [n for n, _ in teams if n not in out]
    rest_s = [t for i, t in enumerate(st) if i not in used and "colour" in t]
    if len(rest_r) == 1 and len(rest_s) == 1:  # e.g. roster "Blue" vs scoreboard "Dark"
        out[rest_r[0]] = rest_s[0]["colour"]
    return out


def font(size, bold=False):
    names = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"] if bold
             else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Arial.ttf"])
    for d in FONT_DIRS:
        for n in names:
            if os.path.exists(os.path.join(d, n)):
                return ImageFont.truetype(os.path.join(d, n), size)
    return ImageFont.load_default(size)


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def draw_card(w, h, title, teams, colours):
    s = h / 2160
    img = Image.new("RGB", (w, h), (18, 21, 27))
    d = ImageDraw.Draw(img)
    ft, fh, fn, fc = font(int(120 * s), True), font(int(88 * s), True), font(int(72 * s)), font(int(44 * s), True)
    longest = max(len(p) for _, p in teams)
    line = min(105 * s, (h - 720 * s - 140 * s) / max(longest, 1))
    # Layout is drawn from y = 160 (title top) to the last name; centre that block vertically.
    dy = (h - (680 * s + (longest - 1) * line + 50 * s) - 160 * s) / 2
    d.text((w / 2, 230 * s + dy), title, font=ft, fill=(240, 240, 240), anchor="mm")
    for k, (name, players) in enumerate(teams):
        cx = w * (k + 1) / (len(teams) + 1)
        rgb = hex_rgb(colours.get(name, "#808080"))
        light = sum(c * f for c, f in zip(rgb, (0.299, 0.587, 0.114))) > 140
        tw = d.textlength(name, font=fh)
        box = (cx - tw / 2 - 60 * s, 420 * s + dy, cx + tw / 2 + 60 * s, 560 * s + dy)
        d.rounded_rectangle(box, radius=24 * s, fill=rgb, outline=(200, 200, 200) if not light else None,
                            width=max(1, int(3 * s)))
        d.text((cx, 490 * s + dy), name, font=fh, fill=(20, 20, 20) if light else (245, 245, 245), anchor="mm")
        y = 680 * s + dy
        for player, captain in players:
            if captain:
                pw = d.textlength(player, font=fn)
                d.text((cx - 40 * s, y), player, font=fn, fill=(255, 255, 255), anchor="mm")
                d.text((cx - 40 * s + pw / 2 + 24 * s, y), "CAPTAIN", font=fc, fill=(255, 196, 64), anchor="lm")
            else:
                d.text((cx, y), player, font=fn, fill=(215, 218, 224), anchor="mm")
            y += line
    return img


def probe(ffmpeg, path):
    ffprobe = os.path.join(os.path.dirname(ffmpeg), "ffprobe" + os.path.splitext(ffmpeg)[1])
    r = subprocess.run([ffprobe, "-v", "error", "-show_entries",
                        "stream=codec_type,codec_name,profile,width,height,pix_fmt,r_frame_rate,time_base,"
                        "sample_rate,channels,color_space,color_transfer,color_primaries", "-of", "json", path],
                       capture_output=True, text=True, check=True)
    streams = json.loads(r.stdout)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    a = next((s for s in streams if s["codec_type"] == "audio"), None)
    return v, a


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--roster", required=True, help="text file, one 'Team: name, name, ...' line per team")
    p.add_argument("--score", default=None, help="scoreboard json for team colours (default: <video>_score.json)")
    p.add_argument("--title", default=None, help="card title (default: 'Ultimate YYYY-MM-DD' from the file name)")
    p.add_argument("--seconds", type=float, default=8.0, help="how long the card is shown")
    p.add_argument("--out", default=None, help="output video (default: <video>_roster.mp4)")
    p.add_argument("--in-place", action="store_true", help="replace the input video")
    p.add_argument("--png", default=None, help="also save the card image here")
    a = p.parse_args()

    stem = os.path.splitext(a.video)[0]
    file_title, teams = read_roster(a.roster)
    colours = team_colours(teams, a.score or stem + "_score.json")
    m = re.search(r"(\d{4})(\d{2})(\d{2})_\d{6}", os.path.basename(a.video))
    title = a.title or file_title or ("Ultimate " + "-".join(m.groups()) if m else "Ultimate")

    ffmpeg = find_ffmpeg()
    v, au = probe(ffmpeg, a.video)
    w, h = int(v["width"]), int(v["height"])
    img = draw_card(w, h, title, teams, colours)
    if a.png:
        img.save(a.png)

    out = a.video if a.in_place else (a.out or stem + "_roster.mp4")
    tmpdir = tempfile.mkdtemp(prefix="roster_", dir=os.path.dirname(os.path.abspath(out)))
    card_png, card_mp4 = os.path.join(tmpdir, "card.png"), os.path.join(tmpdir, "card.mp4")
    img.save(card_png)

    # Encode the card to match the video exactly (codec, profile, size, rate, pixel format and range,
    # timescale, audio layout) so the two can be joined without re-encoding the game.
    n, fade = a.seconds, min(0.5, a.seconds / 4)
    full_range = v.get("pix_fmt", "").startswith("yuvj")
    vf = f"fade=in:st=0:d={fade},fade=out:st={n - fade}:d={fade}," + \
         ("scale=out_range=full,format=yuvj420p" if full_range else "format=yuv420p")
    enc = (["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18", "-profile:v", (v.get("profile") or "main").lower()]
           if v["codec_name"] == "h264" else ["-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "20", "-tag:v", "hvc1"])
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-framerate", v["r_frame_rate"],
           "-t", str(n), "-i", card_png]
    if au:
        layout = "stereo" if int(au.get("channels", 2)) == 2 else "mono"
        cmd += ["-f", "lavfi", "-t", str(n), "-i", f"anullsrc=r={au['sample_rate']}:cl={layout}"]
    cmd += ["-vf", vf, "-r", v["r_frame_rate"], *enc,
            "-video_track_timescale", v["time_base"].split("/")[1]]
    if full_range:
        cmd += ["-color_range", "pc"]
    # Same colour description as the game: a change of it mid-stream makes decoders reconfigure at the join.
    for key, opt in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc"),
                     ("color_space", "-colorspace")):
        if v.get(key) and v[key] != "unknown":
            cmd += [opt, v[key]]
    if au:
        cmd += ["-c:a", "aac", "-b:a", "160k", "-shortest"]
    subprocess.run(cmd + [card_mp4], check=True)

    lst = os.path.join(tmpdir, "parts.txt")
    with open(lst, "w") as f:
        f.write(f"file '{card_mp4}'\nfile '{os.path.abspath(a.video)}'\n")
    joined = os.path.join(tmpdir, "joined.mp4")
    print(f"joining card + {os.path.basename(a.video)} ...", flush=True)
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                    "-map", "0", "-c", "copy", joined], check=True)
    os.replace(joined, out)
    for f in (card_png, card_mp4, lst):
        os.remove(f)
    os.rmdir(tmpdir)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
