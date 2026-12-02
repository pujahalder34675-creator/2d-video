#!/usr/bin/env python3
"""Render frame slice [chunk / total_chunks] into a 24 FPS H.264 MP4 chunk."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.renderer import render_frame_range_to_mp4
from engine.schema import load_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Render one parallel chunk of an episode.")
    parser.add_argument("--episode", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--chunk", type=int, required=True, help="0-indexed chunk number")
    parser.add_argument("--total-chunks", type=int, required=True, help="Total number of chunks")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--assets-dir", default=str(REPO_ROOT / "assets"))
    args = parser.parse_args()

    if args.chunk < 0 or args.chunk >= args.total_chunks:
        raise ValueError(f"chunk {args.chunk} out of range [0, {args.total_chunks - 1}]")

    build_dir = Path(args.build_dir)
    with (build_dir / "timeline.json").open("r", encoding="utf-8") as f:
        timeline = json.load(f)

    ep = load_episode(args.episode)
    total_frames = int(timeline["total_frames"])

    # Align chunk boundaries to even frame indices so 12 FPS on twos stays clean
    raw_start = (total_frames * args.chunk) // args.total_chunks
    raw_end = (total_frames * (args.chunk + 1)) // args.total_chunks
    start_f = raw_start - (raw_start % 2)
    end_f = total_frames if args.chunk == args.total_chunks - 1 else (raw_end - (raw_end % 2))

    out_mp4 = build_dir / "chunks" / f"chunk_{args.chunk}.mp4"
    t0 = time.time()
    print(f"[render_chunk] Chunk {args.chunk}/{args.total_chunks}: frames [{start_f}, {end_f}) ({end_f - start_f} frames) using {args.workers} workers...")
    render_frame_range_to_mp4(
        episode=ep,
        timeline=timeline,
        assets_root=Path(args.assets_dir),
        mouth_cues_dir=build_dir / "mouth_cues",
        out_mp4=out_mp4,
        start_frame_24=start_f,
        end_frame_24=end_f,
        workers=args.workers,
    )
    dt = time.time() - t0
    print(f"[render_chunk] Done -> {out_mp4} in {dt:.1f}s")


if __name__ == "__main__":
    main()
