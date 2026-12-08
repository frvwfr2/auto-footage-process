"""Process a folder of Insta360 recordings into one auto-framed video per game, end to end.

Recordings are grouped into games by the timestamp in their names: the camera splits one continuous recording
into chunks that share it (VID_20260926_085823_00_187.insv, ..._188, ... = one game started at 08:58:23).
For each game, in order:

  1. SDK stitch each chunk (Insta360 Media SDK: seamless, levelled), cut a 1 fps band of the field, detect people.
  2. Calibrate the field once for the game (the camera doesn't move during a recording), trying in turn:
       - rotation against --reference (same spot as an earlier calibrated recording),
       - a painted near sideline (white or blue) + the camera height + the goal-line lineups,
       - the area where players run (no usable lines).
     A preview image of the fitted field is written next to the calibration: check it.
  3. Find play and the first pull of each half (game clock), render it with the virtual camera, join the
     chunks into one video.
  4. Optionally upload to YouTube ("Ultimate YYYY-MM-DD HH:MM") and delete the bulky intermediates.

Steps already done are skipped, so it can be re-run after a crash. Raw recordings are never modified.

    python process_games.py F:\\DCIM\\Camera01 --date 20260926 --upload --cleanup
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

import cv2

import field_fit as ff
from auto_calibrate import background
from calibrate import FIELDS, draw_field
from geometry import FieldMap, Geometry

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NAME = re.compile(r"^VID_(\d{8})_(\d{6})_\d+_(\d+)\.insv$", re.IGNORECASE)


def run(script, *args):
    print(f"--- {script} {os.path.basename(str(args[0])) if args else ''}", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, script), *map(str, args)], check=True)


def find_games(folder, date=None):
    games = defaultdict(list)
    for p in glob.glob(os.path.join(folder, "VID_*.insv")):
        m = NAME.match(os.path.basename(p))
        if m and (date is None or m.group(1) == date):
            games[(m.group(1), m.group(2))].append(p)
    return {k: sorted(v, key=lambda p: int(NAME.match(os.path.basename(p)).group(3))) for k, v in sorted(games.items())}


def analyse(chunks, work, fps):
    for src in chunks:
        base = os.path.splitext(os.path.basename(src))[0]
        sdk = os.path.join(work, base + "_sdk.mp4")
        clip = os.path.join(work, f"{base}_{fps}fps.mp4")
        dets = os.path.join(work, f"{base}_{fps}fps_dets.csv")
        if not os.path.exists(dets):
            if not os.path.exists(clip):
                if not os.path.exists(sdk):
                    run("sdk_stitch.py", src, sdk)
                run("stitch.py", sdk, clip, "--input-format", "equirect", "--fps", fps, "--no-audio", "--y1", 0.78)
            run("detect.py", clip, "--out", dets + ".partial")
            os.replace(dets + ".partial", dets)  # only complete detections get the real name


def calibrate(chunks, work, fps, a):
    """One calibration for the whole game, copied to every chunk. Returns the method used."""
    bases = [os.path.splitext(os.path.basename(c))[0] for c in chunks]
    outs = [os.path.join(work, f"{b}_{fps}fps.calib.json") for b in bases]
    if all(os.path.exists(o) for o in outs):
        with open(outs[0]) as f:
            return json.load(f).get("auto", {}).get("method", "existing")
    with open(os.path.join(work, f"{bases[0]}_{fps}fps.geom.json")) as f:
        geom = json.load(f)
    geo = Geometry(geom)
    L, W, ez = FIELDS[a.field]
    sdk0 = os.path.join(work, bases[0] + "_sdk.mp4")
    img = background(sdk0, geom, 9)
    dets = ff.load_dets([os.path.join(work, f"{b}_{fps}fps_dets.csv") for b in bases])

    H, info = None, {}
    if a.reference:
        with open(a.reference) as f:
            ref_geom = json.load(f)["geometry"]
        H, info = ff.by_rotation(img, geo, a.reference, background(a.reference_source, ref_geom, 9))
        print(f"rotation vs reference: {info}")
        if H is not None:
            info["method"] = "rotation"
    if H is None and a.calibration in ("auto", "line"):
        line = ff.find_sideline(img, geo)
        if line is not None:
            H = ff.from_sideline(line, a.camera_height, L, W, a.camera_x)
            info = {"method": f"{line['color']} sideline", "line_px": line["px"]}
            if a.camera_x is None:
                dx = ff.lineup_shift(FieldMap(geo, H, L, W), dets, L, W, ez)
                if dx is not None:
                    H = ff.shift_field_x(H, dx)
                    info["lineup_shift_m"] = round(float(dx), 1)
                print(f"lineup shift: {dx}")
    if H is None and a.calibration in ("auto", "density"):
        H, share = ff.from_density(geo, dets, a.camera_height, L, W)
        info = {"method": "running-player density", "share_of_runners": round(share, 2)}
    if H is None:
        sys.exit("could not calibrate this game automatically; click the corners with calibrate.py")
    info["camera_height_m"] = a.camera_height
    print(f"calibration: {info}")

    calib = {"geometry": geom, "homography": H.tolist(),
             "field": {"type": a.field, "length": L, "width": W, "endzone": ez}, "points": [], "auto": info}
    for o in outs:
        with open(o, "w") as f:
            json.dump(calib, f, indent=2)
    cv2.imwrite(outs[0].rsplit(".", 1)[0] + ".png", draw_field(img, FieldMap(geo, H, L, W), ez))
    return info["method"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="folder with the camera's VID_*.insv files")
    p.add_argument("--date", default=None, help="only this day, YYYYMMDD (default: every day in the folder)")
    p.add_argument("--games", default=None, help="only these start times, comma-separated HHMMSS (e.g. 085823)")
    p.add_argument("--out", default=os.path.join(ROOT, "output"), help="work/output root")
    p.add_argument("--fps", type=int, default=1, help="analysis frame rate")
    p.add_argument("--camera-height", type=float, default=4.57, help="camera height above the field (m)")
    p.add_argument("--camera-x", type=float, default=None,
                   help="metres along the near sideline from the left corner to the camera (default: from lineups)")
    p.add_argument("--field", choices=FIELDS, default="usau")
    p.add_argument("--calibration", choices=["auto", "line", "density"], default="auto")
    p.add_argument("--reference", default=None, help="calibration of an earlier recording from the same spot")
    p.add_argument("--reference-source", default=None, help="the recording (.insv or SDK .mp4) of --reference")
    p.add_argument("--far-margin", type=float, default=0.0,
                   help="metres past the far sideline still counted as the field (negative: exclude a strip, "
                        "e.g. when another game is right behind)")
    p.add_argument("--render-args", default="--cut-penalty 60", help="extra arguments for render.py")
    p.add_argument("--find-play-args", default="", help="extra arguments for find_play.py")
    p.add_argument("--clock", choices=["auto", "1", "2", "off"], default="auto",
                   help="game clock from each half's first pull: auto = find halftime, 1 = no halves, 2, off")
    p.add_argument("--pulls", default=None, help="pull times by hand (with --games: one game), see process_day.py")
    p.add_argument("--score", action=argparse.BooleanOptionalAction, default=True,
                   help="scoreboard next to the clock (game_score.py)")
    p.add_argument("--final", default=None, help='known final score (with --games: one game), e.g. "White=8,Dark=7"')
    p.add_argument("--roster", default=None,
                   help="roster file (with --games: one game; see add_roster.py): also make game_<stamp>_roster.mp4 "
                        "with a title + roster card in front, which --upload then uploads")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--upload-plain", action="store_true",
                   help="with --roster --upload: also upload the version without the roster card")
    p.add_argument("--title", default=None,
                   help="YouTube title of the uploaded video (default 'Ultimate YYYY-MM-DD HH:MM'; with "
                        "--upload-plain, the plain copy keeps the default)")
    p.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private")
    p.add_argument("--cleanup", action="store_true", help="delete the bulky intermediates after each game")
    p.add_argument("--dry-run", action="store_true", help="only list the games that would be processed")
    a = p.parse_args()
    if bool(a.reference) != bool(a.reference_source):
        p.error("--reference and --reference-source go together")

    games = find_games(a.folder, a.date)
    if a.games:
        keep = set(a.games.split(","))
        games = {k: v for k, v in games.items() if k[1] in keep}
    if not games:
        sys.exit("no recordings found")
    for (day, start), chunks in games.items():
        print(f"  game {day} {start}: {len(chunks)} chunk(s) " + " ".join(os.path.basename(c) for c in chunks))
    if a.dry_run:
        return

    results = []
    for (day, start), chunks in games.items():
        stamp = f"{day}_{start}"
        title = f"Ultimate {day[:4]}-{day[4:6]}-{day[6:]} {start[:2]}:{start[2:4]}"
        work = os.path.join(a.out, f"game_{stamp}")
        os.makedirs(work, exist_ok=True)
        print(f"\n===== {title} ({len(chunks)} chunks) -> {work}", flush=True)
        try:
            analyse(chunks, work, a.fps)
            method = calibrate(chunks, work, a.fps, a)
            margin = f"--far-margin {a.far_margin}"
            cmd = [os.path.join(a.folder, f"VID_{stamp}_*.insv"), "--work", work, "--out", f"game_{stamp}.mp4",
                   "--sdk", "--fps", a.fps, f"--render-args={a.render_args} {margin}",
                   f"--find-play-args={a.find_play_args} {margin}", "--title", a.title or title,
                   "--plain-title", title, "--privacy", a.privacy, "--clock", a.clock]
            if a.roster:
                cmd += ["--roster", os.path.abspath(a.roster)]
            if a.upload_plain:
                cmd.append("--upload-plain")
            if a.pulls:
                cmd += ["--pulls", a.pulls]
            if not a.score:
                cmd.append("--no-score")
            if a.final:
                cmd += ["--final", a.final]
            if a.upload:
                cmd.append("--upload")
            if a.cleanup:
                cmd.append("--cleanup")
            run("process_day.py", *cmd)
            results.append((title, "done", method))
        except (subprocess.CalledProcessError, SystemExit) as e:
            print(f"!!! {title} failed: {e}", flush=True)
            results.append((title, f"FAILED: {e}", ""))
    print("\nsummary:")
    for t, status, method in results:
        print(f"  {t}: {status}" + (f" (calibration: {method})" if method else "")
              + ("  <-- last-resort calibration: check the .calib.png preview" if "density" in method else ""))


if __name__ == "__main__":
    main()
