#!/usr/bin/env python3
"""Losslessly concatenate rendered chunks, mux -14 LUFS 3-layer horror audio, and run ffprobe + volumedetect QA."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.schema import load_episode


def verify_output(mp4_path: Path, expected_dur: float, expected_w: int, expected_h: int, expected_fps: int) -> None:
    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(mp4_path),
    ]
    res = subprocess.run(probe_cmd, check=True, capture_output=True, text=True)
    info = json.loads(res.stdout)

    v_stream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a_stream = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if not v_stream or not a_stream:
        raise RuntimeError(f"Missing video or audio stream in {mp4_path}")

    w = int(v_stream["width"])
    h = int(v_stream["height"])
    v_codec = v_stream["codec_name"]
    a_codec = a_stream["codec_name"]
    r_fps_num, r_fps_den = map(int, v_stream["r_frame_rate"].split("/"))
    fps = r_fps_num / float(r_fps_den)
    actual_dur = float(info["format"]["duration"])

    # Volume check via ffmpeg volumedetect
    vol_cmd = ["ffmpeg", "-i", str(mp4_path), "-af", "volumedetect", "-f", "null", "-"]
    vol_res = subprocess.run(vol_cmd, capture_output=True, text=True)
    m = re.search(r"mean_volume:\s*([-\d\.]+)\s*dB", vol_res.stderr)
    mean_vol = float(m.group(1)) if m else -99.0

    print(f"[ffprobe] Resolution:  {w}x{h} (expected {expected_w}x{expected_h})")
    print(f"[ffprobe] Frame rate:  {fps:.2f} fps (expected {expected_fps})")
    print(f"[ffprobe] Codecs:      video={v_codec}, audio={a_codec}")
    print(f"[ffprobe] Duration:    {actual_dur:.2f}s (timeline={expected_dur:.2f}s)")
    print(f"[volumedetect] Mean:   {mean_vol:.1f} dB (threshold > -35.0 dB)")

    assert (w, h) == (expected_w, expected_h), f"Resolution mismatch: {w}x{h}"
    assert abs(fps - expected_fps) < 0.05, f"FPS mismatch: {fps}"
    assert v_codec == "h264", f"Expected h264 video, got {v_codec}"
    assert a_codec == "aac", f"Expected aac audio, got {a_codec}"
    assert abs(actual_dur - expected_dur) <= 0.35, f"Duration drift too large: {actual_dur} vs {expected_dur}"
    assert mean_vol > -35.0, f"Audio too quiet/silent: mean_volume={mean_vol} dB"
    print("[stitch_episode] ALL FFPROBE & AUDIO QA CHECKS PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Concatenate chunks, mux master audio, and verify MP4.")
    parser.add_argument("--episode", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--total-chunks", type=int, required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    build_dir = Path(args.build_dir)
    ep = load_episode(args.episode)
    with (build_dir / "timeline.json").open("r", encoding="utf-8") as f:
        timeline = json.load(f)

    chunks_dir = build_dir / "chunks"
    concat_file = build_dir / "concat_list.txt"
    lines = []
    for i in range(args.total_chunks):
        cpath = (chunks_dir / f"chunk_{i}.mp4").resolve()
        if not cpath.exists():
            raise FileNotFoundError(f"Missing rendered chunk: {cpath}")
        lines.append(f"file '{cpath.as_posix()}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    master_wav = build_dir / "master_audio.wav"
    if not master_wav.exists():
        raise FileNotFoundError(f"Missing master audio: {master_wav}")

    out_mp4 = Path(args.out) if args.out else (build_dir / f"{ep.episode_id}.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-i",
        str(master_wav),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-metadata",
        f"title={ep.title_en}",
        "-metadata",
        f"comment={ep.episode_id}",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"[stitch_episode] Stitched final episode -> {out_mp4}")

    verify_output(
        mp4_path=out_mp4,
        expected_dur=float(timeline["total_duration_sec"]),
        expected_w=ep.width,
        expected_h=ep.height,
        expected_fps=ep.fps,
    )


if __name__ == "__main__":
    main()
