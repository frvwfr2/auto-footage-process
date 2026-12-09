"""Turn a day's recordings into one auto-framed game video.

For each recording (in name order): wait until its analysis pass (analyze_all.ps1) has finished and find the
play segments; then find the first pull of each half for the game clock (game_clock.py) and the score
(game_score.py), render the segments with the virtual camera, clock and scoreboard, and finally join
everything into one video. Each
recording needs <work>/<name>_1fps.calib.json (calibrate.py or auto_calibrate.py). Steps already done are
skipped, so it can be re-run after a crash or a settings change (delete the outputs you want redone).

    python process_day.py "F:\\DCIM\\Camera01\\VID_20261015_*.insv" --work ..\\output\\20261015 --out game.mp4

--upload sends the finished video to YouTube (youtube_upload.py; one-time setup in the README). --cleanup then
deletes the bulky intermediates of these recordings (SDK stitches, analysis clips, per-recording renders),
keeping the final video and the small analysis files (calibrations, detections, segments, timelines).
With --upload, nothing is deleted unless the upload succeeded. Raw recordings are never touched.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import pandas as pd

from stitch import find_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))


def run(script, *args):
    print(f"\n=== {script} {' '.join(map(str, args[:1]))}", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, script), *map(str, args)], check=True)


def wait_for_dets(clip, dets, poll=60):
    """detect.py writes its CSV progressively; it's complete once it reaches the clip's last frames."""
    while True:
        if not os.path.exists(clip) and os.path.exists(dets) and time.time() - os.path.getmtime(dets) > 60:
            return  # the clip was cleaned up after an earlier, finished run
        if os.path.exists(clip) and os.path.exists(dets):
            n = int(cv2.VideoCapture(clip).get(cv2.CAP_PROP_FRAME_COUNT))
            try:
                last = pd.read_csv(dets, usecols=["frame"]).frame.max()
            except (ValueError, pd.errors.EmptyDataError):
                last = -1
            if n > 0 and last >= n - 8 and time.time() - os.path.getmtime(dets) > 20:
                return
        print(f"waiting for {os.path.basename(dets)} ...", flush=True)
        time.sleep(poll)


def cleanup(work, bases, fps, delete_video=None):
    """Delete the large generated files of these recordings in work; returns bytes freed."""
    targets = []
    for base in bases:
        targets += [os.path.join(work, f"{base}_sdk.mp4"), os.path.join(work, f"{base}_sdk.mp4.partial.mp4"),
                    os.path.join(work, f"{base}_{fps}fps.mp4"), os.path.join(work, f"{base}_game.mp4"),
                    os.path.join(work, f"{base}_game_segments")]
    targets.append(os.path.join(work, "game_parts.txt"))
    if delete_video:
        targets.append(delete_video)
    freed = 0
    for t in targets:
        if os.path.isdir(t):
            freed += sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(t) for f in fs)
            shutil.rmtree(t)
        elif os.path.isfile(t):
            freed += os.path.getsize(t)
            os.remove(t)
    return freed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", help="glob of raw recordings")
    p.add_argument("--work", required=True, help="analysis directory (analyze_all.ps1 -OutDir)")
    p.add_argument("--out", required=True, help="final video file name (placed in --work if relative)")
    p.add_argument("--render-args", default="", help="extra arguments for render.py, e.g. \"--cut-penalty 800\"")
    p.add_argument("--find-play-args", default="", help="extra arguments for find_play.py")
    p.add_argument("--sdk", action="store_true", help="the work dir was analysed with analyze_all.ps1 -Sdk")
    p.add_argument("--fps", type=int, default=1, help="analysis frame rate used by analyze_all.ps1 -Fps "
                                                      "(4 for work dirs made before 1 fps became the default)")
    p.add_argument("--clock", choices=["auto", "1", "2", "off"], default="auto",
                   help="burn in a game clock from each half's first pull (game_clock.py): auto = find halftime, "
                        "1 = one clock for the whole game, 2 = two halves, off = none")
    p.add_argument("--pulls", default=None,
                   help="pull times by hand instead (comma-separated, one per half, time since the start of the "
                        "first recording: s, m:ss or h:mm:ss)")
    p.add_argument("--score", action=argparse.BooleanOptionalAction, default=True,
                   help="scoreboard next to the clock, worked out from the lineups (game_score.py)")
    p.add_argument("--final", default=None, help='known final score for points no one could be given, '
                                                 'e.g. "White=8,Dark=7"')
    p.add_argument("--roster", default=None,
                   help="roster file (see add_roster.py): also write <out>_roster.mp4 with a title + roster card "
                        "in front; with --upload, that version is the one uploaded")
    p.add_argument("--upload", action="store_true", help="upload the final video to YouTube")
    p.add_argument("--upload-plain", action="store_true",
                   help="with --roster --upload: also upload the version without the roster card (--plain-title)")
    p.add_argument("--title", default=None, help="YouTube title (default: 'Ultimate <date from file names>')")
    p.add_argument("--plain-title", default=None, help="YouTube title of the --upload-plain video "
                                                       "(default: 'Ultimate <date from file names>')")
    p.add_argument("--description", default="")
    p.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private")
    p.add_argument("--cleanup", action="store_true",
                   help="delete the bulky intermediates after the join (and after a successful --upload)")
    p.add_argument("--delete-video-after-upload", action="store_true",
                   help="with --upload --cleanup: also delete the local final video once it's on YouTube")
    a = p.parse_args()

    out = a.out if os.path.isabs(a.out) else os.path.join(a.work, a.out)
    parts = []
    sources = sorted(glob.glob(a.sources))
    bases = [os.path.splitext(os.path.basename(s))[0] for s in sources]
    stems = [os.path.join(a.work, f"{base}_{a.fps}fps") for base in bases]
    for stem in stems:
        calib = stem + ".calib.json"
        if not os.path.exists(calib):
            sys.exit(f"missing calibration {calib}")
        wait_for_dets(stem + ".mp4", stem + "_dets.csv")
        if not os.path.exists(stem + "_dets_segments.json"):
            run("find_play.py", stem + "_dets.csv", "--calib", calib, *a.find_play_args.split())

    clock_args = []
    if a.clock != "off":  # needs every recording's play segments: halftime can fall in any of them
        clock = os.path.splitext(out)[0] + "_clock.json"
        if not os.path.exists(clock):
            extra = ["--pulls", a.pulls] if a.pulls else []
            run("game_clock.py", a.sources, "--work", a.work, "--out", clock, "--fps", a.fps,
                "--halves", a.clock, *extra)
        clock_args = ["--clock", clock]
        if a.score:  # needs the clock's halves; shirt colours come from the SDK stitches while they exist
            score = os.path.splitext(out)[0] + "_score.json"
            if not os.path.exists(score):
                extra = (["--sdk"] if a.sdk else []) + (["--final", a.final] if a.final else [])
                run("game_score.py", a.sources, "--work", a.work, "--clock", clock, "--out", score,
                    "--fps", a.fps, *extra)
            clock_args += ["--score", score]
        # Second pass now that the pulls are known: short bursts of running in the break before a pull (subs,
        # the receiving team jogging to its end) no longer bridge the break into the video. Segments older than
        # the clock haven't had this pass yet.
        for stem in stems:
            segs = stem + "_dets_segments.json"
            if os.path.getmtime(segs) < os.path.getmtime(clock):
                run("find_play.py", stem + "_dets.csv", "--calib", stem + ".calib.json", "--clock", clock,
                    *a.find_play_args.split())

    for src, base, stem in zip(sources, bases, stems):
        segs = stem + "_dets_segments.json"
        game = os.path.join(a.work, base + "_game.mp4")
        if a.sdk:  # render from the SDK stitch (analyze_all.ps1 -Sdk), not the raw dual-fisheye file
            src = os.path.join(a.work, base + "_sdk.mp4")
        with open(segs) as f:
            if not json.load(f):
                print(f"no play found in {base}")
                continue
        if not os.path.exists(game):
            run("render.py", src, stem + "_dets.csv", segs, "--calib", stem + ".calib.json", "--out", game,
                *a.render_args.split(), *clock_args)
        parts.append(game)

    if not parts:
        sys.exit("nothing rendered")
    lst = os.path.join(a.work, "game_parts.txt")
    with open(lst, "w") as f:
        f.write("".join(f"file '{os.path.abspath(x)}'\n" for x in parts))
    subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", lst, "-c", "copy", out], check=True)
    print(f"\nwrote {out} from {len(parts)} recordings")

    final = out
    if a.roster:  # a separate copy, so the version without names stays available
        final = os.path.splitext(out)[0] + "_roster.mp4"
        run("add_roster.py", out, "--roster", a.roster, "--out", final)

    uploads = []
    if a.upload:
        from youtube_upload import upload
        date = next((t for t in bases[0].split("_") if t.isdigit() and len(t) == 8), "")
        default_title = f"Ultimate {date[:4]}-{date[4:6]}-{date[6:]}".strip(" -")
        todo = [(final, a.title or default_title)]
        if a.roster and a.upload_plain:
            todo.append((out, a.plain_title or default_title))
        for path, title in todo:
            print(f"uploading {os.path.basename(path)} to YouTube as '{title}' ({a.privacy}) ...", flush=True)
            vid = upload(path, title, a.description, a.privacy)  # raises (and skips cleanup) if it fails
            print(f"uploaded: https://youtu.be/{vid}")
            uploads.append(path)
    if a.cleanup:
        freed = cleanup(a.work, bases, a.fps)
        if a.delete_video_after_upload:
            for path in uploads:
                freed += os.path.getsize(path)
                os.remove(path)
        print(f"cleanup: freed {freed / 1e9:.1f} GB in {a.work}")


if __name__ == "__main__":
    main()
