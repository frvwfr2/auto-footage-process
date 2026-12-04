"""Assign in-play detections to two teams by jersey colour, splitting tracks at cross-team ID swaps.

Each detection's upper-body crop is scored by OpenCLIP against two text prompts
("a photo of a person wearing a <colour> jersey"; colours via --colors). Detections whose box overlaps
another player's are skipped as evidence: in ultimate the marker is usually within a metre of the
thrower, and a crop containing both jerseys is ambiguous. Labels are smoothed along each track; where a
track's team flips for longer than --min-seg-s the tracker has swapped identities, so the track is split.

Rewrites the tracks CSV with `team` (0 = first colour, 1 = second, -1 = not in play), `team_conf`
(per-track agreement, 0.5-1) and `raw_track_id` (the tracker's id), and writes <tracks>_teams.jpg.
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch


def in_play_ids(df, L, W, inset, frac_min, min_frames):
    inside = df.field_x.between(inset, L - inset) & df.field_y.between(inset, W - inset)
    frac = inside.groupby(df.track_id).mean()
    n = df.groupby("track_id").size()
    return set(frac[(frac >= frac_min) & (n >= min_frames)].index)


def overlapped(boxes, thresh=0.1):
    """True for boxes where another box covers more than `thresh` of their area."""
    x1, y1, x2, y2 = boxes.T
    ix = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None)
    iy = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
    inter = ix * iy
    np.fill_diagonal(inter, 0)
    return (inter / ((x2 - x1) * (y2 - y1))[:, None]).max(1) > thresh


def segments(labels, min_len):
    """Run-length segments of a label sequence, absorbing runs shorter than min_len into a neighbour."""
    runs = []
    for i, l in enumerate(labels):
        if runs and runs[-1][0] == l:
            runs[-1][2] = i + 1
        else:
            runs.append([l, i, i + 1])
    merged = []
    for r in runs:
        if merged and (r[2] - r[1] < min_len or merged[-1][0] == r[0]):
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    if len(merged) > 1 and merged[0][2] - merged[0][1] < min_len:
        merged[1][1] = merged[0][1]
        merged.pop(0)
    return merged


class ClipScorer:
    def __init__(self, colours, device):
        import open_clip
        self.model, _, self.pre = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
        self.model.eval()
        self.device = device
        tok = open_clip.get_tokenizer("ViT-B-32")
        with torch.no_grad():
            t = self.model.encode_text(tok([f"a photo of a person wearing a {c} jersey" for c in colours]).to(device))
            self.text = (t / t.norm(dim=-1, keepdim=True)).float()

    @torch.no_grad()
    def __call__(self, crops_rgb):
        from PIL import Image
        b = torch.stack([self.pre(Image.fromarray(c)) for c in crops_rgb]).to(self.device)
        e = self.model.encode_image(b).float()
        e = e / e.norm(dim=-1, keepdim=True)
        return (100 * e @ self.text.T).softmax(-1)[:, 1].cpu().numpy()  # P(second colour)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("tracks_csv")
    p.add_argument("--calib", required=True)
    p.add_argument("--colors", nargs=2, default=["white", "black"], metavar=("TEAM0", "TEAM1"))
    p.add_argument("--inset", type=float, default=2.0)
    p.add_argument("--in-play", type=float, default=0.5)
    p.add_argument("--min-frames", type=int, default=12)
    p.add_argument("--every", type=int, default=2, help="score every Nth frame")
    p.add_argument("--fps", type=float, default=24)
    p.add_argument("--min-seg-s", type=float, default=1.5, help="shortest team run kept as its own segment")
    a = p.parse_args()

    with open(a.calib) as f:
        fld = json.load(f)["field"]
    df = pd.read_csv(a.tracks_csv)
    if "raw_track_id" in df:  # re-running: start from the tracker's ids
        df["track_id"] = df.raw_track_id
    df = df.drop(columns=["raw_track_id", "team", "team_conf"], errors="ignore")
    ids = in_play_ids(df, fld["length"], fld["width"], a.inset, a.in_play, a.min_frames)
    sub = df[df.track_id.isin(ids)]
    by_frame = {f: g for f, g in sub.groupby("frame") if f % a.every == 0}

    scorer = ClipScorer(a.colors, "cuda" if torch.cuda.is_available() else "cpu")
    p_second = {}
    batch, batch_idx = [], []
    samples = {}

    def flush():
        if batch:
            p_second.update(zip(batch_idx, scorer(batch)))
            batch.clear()
            batch_idx.clear()

    cap = cv2.VideoCapture(a.video)
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = by_frame.get(fi)
        if g is not None:
            boxes = g[["x1", "y1", "x2", "y2"]].values
            for r, occ in zip(g.itertuples(), overlapped(boxes)):
                if occ:
                    continue
                x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
                crop = frame[max(y1, 0):y1 + int(0.6 * (y2 - y1)), max(x1, 0):x2]
                if crop.size == 0:
                    continue
                batch.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                batch_idx.append(r.Index)
                if y2 - y1 > 60 and r.track_id not in samples:
                    samples[r.track_id] = frame[max(y1, 0):y2, max(x1, 0):x2].copy()
            if len(batch) >= 256:
                flush()
        fi += 1
    flush()

    det = pd.Series(p_second)
    df["raw_track_id"] = df.track_id
    df["team"] = -1
    df["team_conf"] = np.nan
    next_id = int(df.track_id.max()) + 1
    n_split = 0
    win = int(a.fps / a.every)  # ~1 s of scored detections
    for tid in sorted(ids):
        rows = df.index[df.track_id == tid]
        scored = det.reindex(rows).dropna()
        if scored.empty:
            continue
        smooth = (scored.rolling(win, center=True, min_periods=1).mean() > 0.5).astype(int)
        lab = smooth.reindex(rows).ffill().bfill().astype(int).values
        for k, (team, s, e) in enumerate(segments(lab, int(a.min_seg_s * a.fps))):
            seg = rows[s:e]
            ev = scored.reindex(seg).dropna()
            df.loc[seg, "team"] = team
            df.loc[seg, "team_conf"] = ((ev > 0.5) == team).mean() if len(ev) else 0.5
            if k:
                df.loc[seg, "track_id"] = next_id
                next_id += 1
                n_split += 1

    df.to_csv(a.tracks_csv, index=False)
    players = df[df.team >= 0]
    per = players.groupby(["frame", "team"]).size().unstack(fill_value=0)
    print(f"{len(det)} detections scored; {len(ids)} in-play tracks, {n_split} cross-team swaps split "
          f"-> {players.track_id.nunique()} tracks")
    print(f"players per frame: {a.colors[0]} median {per[0].median():.0f}, {a.colors[1]} median {per[1].median():.0f}")

    rows_img = []
    for k in (0, 1):
        tiles = []
        for tid in players[players.team == k].raw_track_id.unique():
            if tid in samples and len(tiles) < 24:
                c = samples[tid]
                c = cv2.resize(c, (max(1, int(c.shape[1] * 96 / c.shape[0])), 96))
                c = cv2.copyMakeBorder(c, 14, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40))
                cv2.putText(c, str(tid), (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                tiles.append(c)
        rows_img.append(np.hstack(tiles) if tiles else np.zeros((112, 10, 3), np.uint8))
    wmax = max(r.shape[1] for r in rows_img)
    sheet = np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT) for r in rows_img])
    out = a.tracks_csv.rsplit(".", 1)[0] + "_teams.jpg"
    cv2.imwrite(out, sheet)
    print(f"wrote {a.tracks_csv}, sample sheet {out}")


if __name__ == "__main__":
    main()
