#!/usr/bin/env python3
"""Render a labeled 4x4 PNG QA contact sheet across key shots for visual verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.renderer import WorkerContext, render_single_frame
from engine.schema import load_episode


def _get_font(size: int = 18):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render labeled 4x4 PNG QA contact sheet.")
    parser.add_argument("--episode", required=True)
    parser.add_argument("--timeline", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--assets-dir", default=str(REPO_ROOT / "assets"))
    args = parser.parse_args()

    ep = load_episode(args.episode)
    with Path(args.timeline).open("r", encoding="utf-8") as f:
        tl = json.load(f)

    tl_shots = tl["shots"]
    shot_map = {s.shot_id: s for s in ep.shots}
    cues_dir = Path(args.timeline).parent / "mouth_cues"

    # Sample 16 evenly spaced timestamps across the entire timeline so every tile shows motion/lip-sync progression
    n_tiles = 16
    total_dur = max(0.5, float(tl["total_duration_sec"]))
    sample_times = [(i + 0.5) * total_dur / n_tiles for i in range(n_tiles)]

    ctx = WorkerContext(Path(args.assets_dir), ep.width, ep.height)
    tile_w, tile_h = 480, 270
    header_h = 56
    sheet = Image.new("RGB", (tile_w * 4, tile_h * 4 + header_h), (14, 16, 22))
    draw = ImageDraw.Draw(sheet)
    title_font = _get_font(22)
    label_font = _get_font(15)

    draw.text(
        (20, 14),
        f"QA Contact Sheet | {ep.episode_id} | mode={tl.get('mode')} | {tl.get('shot_count')} shots | {tl.get('total_duration_sec')}s",
        fill=(235, 238, 245),
        font=title_font,
    )

    for tile_idx, t_global in enumerate(sample_times):
        entry = next((e for e in tl_shots if float(e["start_sec"]) <= t_global < float(e["end_sec"])), tl_shots[-1])
        shot = shot_map[entry["shot_id"]]
        cues = None
        cue_path = cues_dir / f"{shot.shot_id}.json"
        if cue_path.exists():
            with cue_path.open("r", encoding="utf-8") as cf:
                cues = json.load(cf).get("mouthCues", [])

        dur = max(0.1, float(entry["end_sec"]) - float(entry["start_sec"]))
        t_shot = max(0.0, min(dur - 0.05, t_global - float(entry["start_sec"])))
        frame_idx = int(round(t_global * ep.fps))

        frame = render_single_frame(ctx, shot, t_shot, t_global, dur, frame_idx, cues)
        thumb = frame.resize((tile_w, tile_h), Image.Resampling.BILINEAR)

        row, col = divmod(tile_idx, 4)
        ox = col * tile_w
        oy = header_h + row * tile_h
        sheet.paste(thumb, (ox, oy))

        # Subtle dark label bar at bottom of tile
        draw.rectangle((ox, oy + tile_h - 28, ox + tile_w, oy + tile_h), fill=(10, 12, 18))
        label = f"#{tile_idx+1:02d} {shot.shot_id} | {shot.set_id} | {shot.speaker} ({t_global:.1f}s)"
        draw.text((ox + 8, oy + tile_h - 23), label, fill=(245, 224, 150), font=label_font)
        draw.rectangle((ox, oy, ox + tile_w - 1, oy + tile_h - 1), outline=(60, 68, 86), width=2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    print(f"[qa_contact_sheet] Saved 4x4 QA contact sheet -> {out_path}")


if __name__ == "__main__":
    main()
