# auto-footage-process

Turns 360° footage of an ultimate frisbee game, filmed with one Insta360 camera on a pole beside the field,
into a watchable, auto-framed game video, without any manual editing:

- stitches the 360° recording into a seamless, level panorama (Insta360 Media SDK),
- finds the players (YOLO11) and maps them onto the field in metres,
- detects when play is on and cuts the breaks between points,
- renders a "virtual camera" that frames the players, with a running game clock and scoreboard burned in,
- optionally uploads the result to YouTube and cleans up the large intermediate files.

There is also a short-clip analysis path (tracking, team assignment, top-down view, per-player distance and
speed) for showcase clips.

It is a working prototype, written and tested on one Windows PC with an NVIDIA GPU. Expect to check the
calibration preview images after each run (see [Checking the results](#checking-the-results)).

## What footage it expects

- **Camera:** an Insta360 X-series 360° camera recording `.insv` video. Developed with 8K footage (two
  3840×3840 lens streams). Files keep the camera's names (`VID_YYYYMMDD_HHMMSS_00_NNN.insv`): the pipeline uses
  them to group a recording's chunks into one game.
- **Placement:** the camera on a pole or stand just behind the near sideline, roughly at midfield, about
  4.5 m (15 ft) high (`--camera-height` if yours is different), not moving during the game.
- **Field:** a standard ultimate field, USAU 110×40 yd by default (`--field wfdf` for 100×37 m). Calibration
  is automatic. It works best with a painted or chalked near sideline, and falls back to where players run.
- **Game:** two teams in contrasting shirt colours. The game clock and scoreboard read ultimate's pulls and
  goal-line lineups (turn them off with `--clock off --no-score` for other sports).

## Requirements

| What | Why | Notes |
|---|---|---|
| Windows 10 or 11, 64-bit | Insta360 Media SDK is a Windows executable; helper script is PowerShell | Developed on Windows 11 |
| NVIDIA GPU, recent driver | SDK stitching, CUDA decoding, NVENC encoding, YOLO detection | Developed on an RTX 5070. SDK needs driver ≥ 470 |
| Python 3.12 or newer | The pipeline | Developed with 3.14 |
| ffmpeg (full build with NVENC) | Cutting, reprojecting and encoding video | See step 3 below |
| Insta360 Media SDK for Windows | Seamless stitching of `.insv` files | Free, but you have to apply for it (step 4) |
| Disk space | Intermediate stitches are ~0.9 GB per minute of footage, renders ~0.45 GB per minute of play | A 90-minute game needs ~100–130 GB while it runs; `--cleanup` deletes most of it afterwards |
| Google Cloud project (optional) | YouTube upload | Step 6 |

## Installation

All commands are PowerShell, run from the repo folder unless noted.

### 1. Get the code

```powershell
git clone <this repo's URL> auto-footage-process
cd auto-footage-process
```

### 2. Python environment

Install Python 3.12+ from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then:

```powershell
python -m venv .venv
# PyTorch with CUDA. cu128 suits RTX 50-series and most recent cards. For other cards,
# get the matching command from https://pytorch.org/get-started/locally/ (Windows, Pip, CUDA).
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check that PyTorch sees the GPU (should print `True`):

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

The YOLO11 person-detection weights (`yolo11m.pt`, ~40 MB) download automatically the first time detection runs.

If PowerShell refuses to run scripts (`analyze_all.ps1`, or `.venv\Scripts\Activate.ps1`), allow local scripts
once for your user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 3. ffmpeg

Any recent **full** build with NVENC works. The easiest way:

```powershell
winget install Gyan.FFmpeg
```

Then open a new terminal and check that `ffmpeg -hide_banner -encoders | findstr nvenc` lists `h264_nvenc`
and `hevc_nvenc`. `ffprobe` must be in the same folder as `ffmpeg` (it is in these builds).

The pipeline looks for ffmpeg in this order:
1. the `FFMPEG` environment variable (full path to `ffmpeg.exe`),
2. `PATH`,
3. any `tools\**\bin\ffmpeg.exe` inside this repo (unzip a build from https://www.gyan.dev/ffmpeg/builds/ there).

### 4. Insta360 Media SDK (stitching)

Insta360 doesn't distribute the SDK publicly: you apply for it once and get your own download. It isn't
included in this repo and shouldn't be committed to it.

1. **Apply.** Go to Insta360's SDK application page, https://www.insta360.com/sdk/apply (also linked from the
   developer page https://www.insta360.com/developer/home, "Apply for SDK"). Sign in with (or create) an
   Insta360 account and fill in the form:
   - SDK type: the **Media SDK** for **desktop / Windows (C++)**. You don't need the Camera SDK (that is for
     controlling a camera live).
   - Your camera model.
   - Intended use, e.g. "offline stitching of my own 360° recordings of sports games for personal/club video
     analysis".
2. **Wait for approval.** Insta360 reviews applications by hand and replies by email with a download link or
   portal access, usually within a few business days. If you hear nothing, use the contact options on the
   developer page, or the SDK GitHub organisation https://github.com/Insta360Develop.
3. **Download** the Windows package (a zip named like `MediaSDK-<version>-<date>-win64`). Developed with
   version 3.1.5; other 3.x versions should work, since the pipeline only uses the bundled `MediaSDKTest.exe`
   command-line tool.
4. **Unzip it into this repo's `tools` folder** (git-ignored), so the result looks like:

   ```
   auto-footage-process\tools\MediaSDK-3.1.5\bin\MediaSDKTest.exe
   auto-footage-process\tools\MediaSDK-3.1.5\bin\models\...
   ```

   Keep the `bin` folder intact: the exe loads its stitching models from `bin\models` and its DLLs from `bin`.
   To keep the SDK somewhere else, point the `INSTA360_SDK` environment variable at the exe instead:

   ```powershell
   [Environment]::SetEnvironmentVariable("INSTA360_SDK", "D:\sdk\MediaSDK-3.1.5\bin\MediaSDKTest.exe", "User")
   ```

   (open a new terminal afterwards). If both exist, `INSTA360_SDK` wins.
5. **Test it** on one recording (a 5-minute chunk takes a few minutes):

   ```powershell
   cd pipeline
   ..\.venv\Scripts\python.exe sdk_stitch.py E:\DCIM\Camera01\VID_xxx.insv ..\output\test_sdk.mp4
   ```

   The result should be a seamless, level 6912×3456 panorama. If the exe fails to start, install the latest
   NVIDIA driver and the Microsoft Visual C++ Redistributable (x64), https://aka.ms/vs/17/release/vc_redist.x64.exe.

### 5. Copy your footage

Copy the `.insv` files off the camera's SD card (they are under `DCIM\Camera01`), or point the pipeline at the
card directly. Keep the original file names.

### 6. YouTube upload (optional)

Only needed for `--upload`. One-time setup, with the Google account that owns the channel:

1. https://console.cloud.google.com: create a project (e.g. "auto-footage-process").
2. APIs & Services, Library: enable **YouTube Data API v3**.
3. APIs & Services, OAuth consent screen: External, fill in the app name and your email; under Test users
   add your own Google account.
4. APIs & Services, Credentials: Create credentials, OAuth client ID, **Desktop app**. Download the JSON
   and save it as `%APPDATA%\auto-footage-process\client_secret.json`.
5. Run one upload by hand (`python youtube_upload.py <video> --title test` from `pipeline`): a browser opens to
   sign in and approve. The token is saved next to the client secret, so later uploads are unattended.

Limits: each upload costs 1,600 of the default 10,000 daily API units (≈ 6 uploads/day). Uploads from an API
project that hasn't passed Google's audit are forced to **private**. Change visibility in YouTube Studio, or
request the audit (YouTube API Services audit form) to allow unlisted/public uploads. While the consent
screen is in "Testing", the sign-in token expires after 7 days, so you'd re-approve weekly. Switching the consent
screen to "In production" avoids that; for your own account you just click through Google's "unverified app"
warning at the one-time sign-in.

Keep `client_secret.json` and the token private. They live outside the repo, and `.gitignore` excludes them.

## Quick start: camera folder → one video per game

```powershell
cd pipeline
..\.venv\Scripts\python.exe process_games.py E:\DCIM\Camera01 --date 20261027 --dry-run   # list the games found
..\.venv\Scripts\python.exe process_games.py E:\DCIM\Camera01 --date 20261027              # process them
```

Each game ends up in `output\game_<date>_<time>\game_<date>_<time>.mp4`. Add `--upload --cleanup` to upload to
YouTube and delete the large intermediates afterwards. With `--upload`, nothing is deleted unless YouTube
confirmed the upload, and raw recordings are never touched.

Expect roughly real time or a bit slower per step on a recent GPU (SDK stitch ~1.3× real time, render ~1.4×).
Re-running skips finished steps, so an interrupted run just continues.

### Checking the results

After a run, look in `output\game_<stamp>\` at:

- `*_1fps.calib.png`: the fitted field outline (red) drawn over the panorama. If it doesn't sit on the field,
  see [Calibration](#calibration) below.
- `*_dets_timeline.png`: people on the field and their speed over time; shaded = kept as play.
- `game_<stamp>_score.json`: per point, who pulled, who scored, and whether the guess is `sure`.

### Adapting to your field and camera

| Situation | Option |
|---|---|
| Camera not ~4.57 m high | `--camera-height <metres>` |
| WFDF field (100×37 m) | `--field wfdf` |
| Another game right behind the far sideline | `--far-margin -5` |
| Camera too twitchy / too lazy | `--render-args "--cut-penalty 400"` (higher = fewer camera moves; default 60 in `process_games.py`) |
| Smaller, faster renders | `--render-args "--width 1920 --height 1080"` (default output is 4K) |
| No halves, or no clock wanted | `--clock 1` / `--clock off` |
| No scoreboard | `--no-score` |
| You know the final score | `--final "White=8,Dark=7"` |
| Same spot as an earlier, well-calibrated game | `--reference <that game's _1fps.calib.json> --reference-source <its .insv or _sdk.mp4>` |
| Field not centred in the SDK panorama | see the `-Yaw` note under [Insta360 Media SDK details](#insta360-media-sdk-details) |

Video titles are "Ultimate YYYY-MM-DD HH:MM"; `process_day.py --title` sets your own.

### Roster card at the start

`add_roster.py` puts an 8-second card listing both teams in front of a finished video. Only the card is
encoded and the game is joined by stream copy, so it takes seconds. Write a text file, one line per team,
captains marked `(captain)`; players are sorted by last name with the captain first, and the team headers take
the shirt colours measured for the scoreboard when the team names match (`White`, `Dark`):

```
Title: Spring League Final
White: Pat Rivera (captain), Sam Ortiz, Alex Chen
Dark: Jordan Lee (captain), Casey Brooks, Riley Adams
```

The `Title:` line is optional (default "Ultimate YYYY-MM-DD").

```powershell
python add_roster.py ..\output\game_<stamp>\game_<stamp>.mp4 --roster roster.txt             # writes game_<stamp>_roster.mp4
python add_roster.py ..\output\game_<stamp>\game_<stamp>.mp4 --roster roster.txt --in-place  # replaces the video
```

`--seconds`, `--title` and `--png card.png` (save the card image to check it) are optional. The roster file
holds people's names, so keep it out of the repo (`output\` is git-ignored).

Or let `process_games.py` (or `process_day.py`) do it: `--roster <file>` writes `game_<stamp>_roster.mp4` next to
the plain video after the join, and `--upload` then uploads the roster version. `--upload-plain` also uploads the
version without names, under the default "Ultimate YYYY-MM-DD HH:MM" title; `--title` sets the roster version's:

```powershell
python process_games.py E:\DCIM\Camera01 --date 20261208 --roster ..\output\game_20261208_124021\roster.txt `
    --upload --upload-plain --title "Spring League Final"
```

---

## Reference

The rest of this README describes the individual steps and scripts in more detail. All commands run from the
`pipeline` folder with the venv's Python (`..\.venv\Scripts\python.exe`, or `python` after
`..\.venv\Scripts\Activate.ps1`).

### What `process_games.py` does

Chunks that share a start timestamp (`VID_20260926_085823_00_187` … `_190`) are one continuous recording,
i.e. one game. Per game: SDK stitch → 1 fps band + detection → calibration → find play → render → join →
upload as "Ultimate YYYY-MM-DD HH:MM" → delete intermediates. `--games 085823` picks single games.

#### Calibration

Calibration is automatic (`field_fit.py`), tried in this order:

1. `--reference <calib> --reference-source <recording>`: same camera spot as an earlier calibrated recording
   (measures the rotation from distant scenery; skipped automatically if the scenery doesn't match).
2. A painted near sideline (white chalk or blue paint) + `--camera-height` (default 4.57 m = 15 ft) + the
   goal-line lineups between points to place the field along it (or `--camera-x` metres from the left corner).
3. No usable lines (e.g. turf with several sports' markings): the field-sized rectangle where players run.

`--calibration line|density` forces a method. If a calibration is wrong, replace the game's
`*_1fps.calib.json` files (e.g. by clicking the corner cones with `calibrate.py`), delete its `*_segments.json`,
and re-run.

#### Game clock

`game_clock.py`, on by default: a clock in the top-left corner counts up from the first pull
of each half and keeps running between points (it jumps forward where breaks were cut). A pull is both teams
standing on their goal lines, then both lines emptying; halftime is the one break that is ≥ 4 min and at least
twice as long as any other. `--clock 1` for games without halves, `--clock 2` to force two, `--clock off`.
If a pull is wrong, pass `--pulls 2:55,33:37` (one per half, time since the start of the first recording) or
edit `game_<stamp>_clock.json`, then delete the per-recording `*_game.mp4` renders and re-run.

#### Scoreboard

`game_score.py`, on by default, `--no-score` to skip: one compact row before the clock, the score
per team with a thin bar in each team's shirt colour and a dot after the team that received the first pull.
After a goal the scoring team pulls from the end zone it scored in, so the end each point is pulled from says
who scored the one before; the teams are told apart (and named "White", "Dark", ...) by shirt colours sampled
from every lineup. The last point of a half has no next pull and is a guess from where play stopped; give the
real final with `--final "White=8,Dark=7"` to settle points no one could be given.

### Step by step (long recordings → auto-framed game video)

`process_games.py` runs these for you; use them directly for more control.

```powershell
# 1. Fast analysis pass (SDK stitch + 1 fps band + person detection; -Fps to change)
powershell -ExecutionPolicy Bypass -File analyze_all.ps1 -OutDir ..\output\20261015 -Sdk "E:\DCIM\Camera01\VID_20261015_*.insv"

# 2. Calibrate each camera setup once: automatically ...
python auto_calibrate.py ..\output\20261015\VID_x_sdk.mp4 --input-format equirect --out ..\output\20261015\VID_x_1fps.calib.json
#    ... or by clicking the corner cones on the analysis clip
python calibrate.py ..\output\20261015\VID_x_1fps.mp4

# 3. Find play, render with the virtual camera and join the recordings (optionally upload + clean up)
python process_day.py "E:\DCIM\Camera01\VID_20261015_*.insv" --work ..\output\20261015 --out game.mp4 --sdk
```

Or step 3 by hand per recording:

```powershell
python find_play.py ..\output\20261015\VID_x_1fps_dets.csv --calib ..\output\20261015\VID_x_1fps.calib.json
python render.py ..\output\20261015\VID_x_sdk.mp4 ..\output\20261015\VID_x_1fps_dets.csv `
    ..\output\20261015\VID_x_1fps_dets_segments.json --calib ..\output\20261015\VID_x_1fps.calib.json --out game.mp4
```

- **Calibration without clicking** (`auto_calibrate.py`, chalked fields): finds the near sideline in a
  player-free median background and builds the field from its ends + the standard field size. For later
  recordings of the same field, `--reference <calib> --reference-source <its .insv>` measures the camera's
  rotation (turn + tilt) from distant scenery and any shift from the sideline, and transfers the calibration.
- **Play detection** (`find_play.py`): play = 6–24 people inside the field (up to `--far-margin` m past
  the far sideline) and someone sprinting: the 90th-percentile speed must reach 54% of the recording's own
  fast-moment speed to start play and stay above 46% to continue (`--start-frac`/`--min-frac`; relative so a
  calibration that's off in scale doesn't break it; `--start-sprint`/`--min-sprint` set absolute m/s). A short
  sprint burst (the pull) joins play starting within `--pull-gap-s 30`. Pauses < 50 s bridged (`--min-gap-s`;
  stoppages inside a point last up to ~45 s), segments < 20 s dropped, padded 8 s before / 5 s after
  (`--pad-before-s`/`--pad-after-s`). Writes `_segments.json` and a `_timeline.png` to check against.
  Once the game clock has found the pulls, `process_day.py` runs it again with `--clock`: runs of "play"
  shorter than 10 s (`--burst-s`) with a pull between them and the next real play are ignored. These are subs
  running on and the receiving team jogging to its end, which would otherwise bridge the whole break into the
  video; short runs inside a point (no pull before the next play) are kept. Pass any of these through
  `process_games.py --find-play-args "..."`.
- **Virtual camera** (`render.py`): renders with ffmpeg v360 (cylindrical, level camera + off-axis shift, so
  the horizon stays straight). Frames the players inside the field, ignoring a 0.5 m band inside the near
  sideline (`--sideline-band`; subs stand just outside it) and anyone who flickers in for < 2 s. When players
  are within 5 m of the near sideline (`--sideline-near`), the stretch of sideline next to them is kept in
  frame too, for sideline catches and out-of-bounds calls (`--no-show-sideline` to frame only the players),
  down to 50° below the horizon (`--max-depression`). Only then: the near sideline is steeply below the
  camera, and keeping it in frame while play is at the far end made shots 2–3× wider than the players need.
  - `--camera shots` (default): holds a framing and snaps to the next. Planned offline over the whole segment
    by dynamic programming: each shot covers every player for its whole duration, cost = width × time +
    `--cut-penalty` per move (default 400; higher = fewer moves). `--min-shot-s 4`, `--max-shot-s 30`,
    `--transition-s 0.3` (snap length). ~1.4x real time to render.
  - `--camera smooth`: continuous following (`--smooth-s`, `--zoom-hold-s`); ~0.65x real time.
  - Composition: `--top-margin` (deg above the highest head), `--slack-above` (share of spare vertical room
    above the players), `--max-depression` (never frame lower than this below the horizon), `--min-fov`/`--max-fov`.
  - Output is 4K (3840×2160) by default: a typical shot spans more of the stitch than 1080p holds, and YouTube
    streams 4K uploads at a higher bitrate. `--width 1920 --height 1080` renders faster and much smaller.
  - Frame rate follows the source (29.97 fps for Insta360 8K) so no motion is dropped; `--fps 24` renders
    faster and smaller. H.264 High profile at `--cq 20` (≈ 60 Mbps at 4K; lower = better and bigger).
  - `--max-seconds 20` renders just the start of each segment for quick previews.
  - `--clock <game_clock.json>` burns in the game clock (subtitle overlay; offset looked up by recording name).

### Short-clip analysis (tracking, teams, top-down)

```powershell
# 1. Stitch -> cropped panorama of the field (writes clip.mp4 + clip.geom.json).
#    From an SDK stitch (recommended):
python stitch.py ..\output\day\VID_x_sdk.mp4 ..\output\clip.mp4 --input-format equirect --y1 0.78 --start 60 --duration 30
#    Or straight from the raw .insv with ffmpeg's own (seamed) stitching:
python stitch.py E:\DCIM\Camera01\VID_x.insv ..\output\clip.mp4 --start 60 --duration 30

# 2. Calibrate once per camera setup: click the field-corner cones (magnifier + cone snapping),
#    or copy the game's _1fps.calib.json to clip.calib.json (same geometry for SDK stitches)
python calibrate.py ..\output\clip.mp4                    # writes clip.calib.json + clip.calib.png preview

# 3. Everything else in one go: track -> teams -> link -> top-down
python run.py ..\output\clip.mp4
```

Clips stitched with the same settings from the same camera setup can share a calibration:
`python run.py ..\output\clip2.mp4 --stitch-from <recording> --start 120 --duration 60 --calib ..\output\clip.calib.json`

| Script | Does | Output |
|---|---|---|
| `track.py` | YOLO11 person detection at native width + BoT-SORT with ReID (`field_botsort_reid.yaml`; without ReID, linking ends with 9 instead of 14 near-full-length identities). Detections > 2 m outside the field are dropped before tracking. | `_tracked.mp4`, `_tracks.csv` (pixels + `field_x/field_y` metres) |
| `teams.py` | In-play tracks (≥ 50% of time ≥ 2 m inside the lines) get a team from OpenCLIP zero-shot ("person wearing a white/black jersey", `--colors red blue`, also on `run.py`: set these to your teams' shirt colours). Overlapping boxes (marker + thrower) are skipped as evidence. Tracks are split where the team flips (tracker swapped two players). | `team`, `team_conf`, `raw_track_id` columns; `_teams.jpg` sample sheet |
| `link_tracks.py` | Repairs foot points of partly hidden players, then joins track fragments of the same team across gaps ≤ 5 s where the distance is physically plausible (global min-cost matching). | `player_id` column |
| `topdown.py` | Bird's-eye video (dots by team, trails) and per-player distance / top speed. | `_topdown.mp4`, `_stats.csv` |

`birdseye.py` renders a ground-plane view of one frame, handy for sanity-checking a calibration (`--calib`).

#### Showcase pieces

From a clip that went through track → teams → link:

```powershell
python demo_video.py clip.mp4 clip_tracks.csv --calib clip.calib.json --still 360   # 4K: panorama + top-down + stats
python demo_video.py clip.mp4 clip_tracks.csv --calib clip.calib.json --layout pano # panorama with boxes, feet, lines
python demo_charts.py game\*_1fps_dets.csv --title "Ultimate ..." --out timeline.png  # whole game: people + speed
```

`demo_video.py --team-names "Red shirts" "Blue shirts"` sets the legend.

On a 30 s test clip (7 v 7): median 14 players per frame in play; 169 raw tracker ids → 47 in-play tracks →
55 after splitting cross-team swaps → 20 player identities, 14 of which cover ≥ 90% of the clip; top speeds
4–8 m/s, distances 40–97 m per 30 s for full-time players.

### How the field mapping works

Every pixel of an equirectangular frame is a viewing direction. Assuming flat ground, each foot point is
projected onto the ground plane (in units of camera height), then a homography fitted from landmarks
maps ground → field metres. The homography also absorbs the unknown camera height and any camera tilt.

Field coordinates: `x` along the sideline from the **left** back line as seen from the camera, `y` from the
**near** sideline. `--field usau` (110×40 yd, default) or `--field wfdf` (100×37 m).

### Insta360 Media SDK details

The SDK has no Python API; `sdk_stitch.py` wraps the prebuilt `MediaSDKTest.exe`, which stitches a whole
recording (it can't trim) to an equirectangular mp4. The command it runs is equivalent to:

```powershell
MediaSDKTest.exe -inputs VID_xxx.insv -output out.mp4 -stitch_type optflow -output_size 6912x3456 `
    -bitrate 120000000 -enable_flowstate -enable_directionlock -enable_h265_encoder
```

On an RTX 5070: 1.3x real time at 6912x3456 HEVC. The default 120 Mbps (≈ 0.9 GB/min; `--bitrate` to change)
is within Insta360's recommended 80–142 Mbps for 8K: every later step re-encodes from this stitch, so detail
lost here can't be recovered. 6912 px across 360° already matches the lenses' own detail (~19 px/degree), so a
larger `-output_size` adds file size, not detail. Optical-flow stitching has no
visible seam, and FlowState + direction lock keep the horizon level and the heading fixed (this also corrects
a tilted camera). Run `MediaSDKTest.exe -help` for its other options.

With direction lock the field sits in the middle of the SDK panorama, so the default crop works. If your field
ends up elsewhere, pass `-Yaw <deg>` to `analyze_all.ps1` (and the same `--yaw` to `auto_calibrate.py`).

### YouTube upload and cleanup

`process_day.py ... --upload` uploads the finished video (`youtube_upload.py`); `--cleanup` then deletes the
bulky intermediates (SDK stitches, analysis clips, per-recording renders), keeping the final video and the small
analysis files (calibrations are useful as `--reference` for the next game at the same field).
`--delete-video-after-upload` also removes the local final video. `--privacy unlisted|public` sets visibility
(subject to the audit limit above).

### Notes / known issues

- Without the SDK (`--input-format dfisheye`, stitching the raw `.insv` with ffmpeg), the stitch defaults
  (`--fov 200 --yaw 180 --equi-width 6912`, crop `x 0.15–0.78`, `y 0.38–0.72`) were tuned on one camera
  position, and there are visible seams; people near a seam can be placed a couple of metres off. Use the SDK.
- Calibration accuracy is ~1–2 m over most of the field, worse at the far end corners (~5 m).
- Players bunched in a stack can merge into one detection box, so a darker team is sometimes undercounted.
- Stitch output is HEVC (NVENC H.264 can't exceed 4096 px wide); renders are H.264.
- `.insv` files hold both lenses as two video streams; renaming to `.mp4` keeps both, but most players only
  show the first.
- Play-detection thresholds have been validated on a limited number of games.

### Ideas / next steps

- Disc detection (needs a custom-trained small-object model), then throws / catches / turnovers.

## License

[PolyForm Noncommercial 1.0.0](LICENSE.md). You're free to use, change and share this tool for any
noncommercial purpose: personal and hobby use, filming your own league or club, schools, charities. Commercial
use, such as selling processed footage or building this into a paid product or service, isn't covered. Ask
the author if you want to do that.

Third-party pieces keep their own licenses: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
(AGPL-3.0), ffmpeg (LGPL/GPL), and the Insta360 Media SDK (Insta360's SDK terms; it isn't included in this
repository, and each user applies for their own copy).
