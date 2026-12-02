#!/usr/bin/env python3
"""Audio-first timeline builder, Rhubarb phonetic cue runner, SRT generator, and 3-layer -14 LUFS FFmpeg mixer."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audio_pipeline.rhubarb_sync import extract_mouth_cues
from audio_pipeline.sfx_synth import SAMPLE_RATE, ensure_starter_sfx
from audio_pipeline.tts_engine import synthesize_line, write_mono_wav
from engine.schema import Episode, Shot, load_episode


def _read_mono_float(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    if sr != SAMPLE_RATE:
        # Linear resample if a user dropped a 44.1k/48k custom WAV
        new_len = max(1, int(round(len(data) * SAMPLE_RATE / float(sr))))
        x_old = np.linspace(0.0, 1.0, len(data), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    return data


def _apply_vocal_fx_ffmpeg(src_wav: Path, dst_wav: Path, voice_fx: str) -> None:
    if voice_fx == "telephone":
        af = "highpass=f=300,lowpass=f=3400,acompressor=threshold=-18dB:ratio=4:attack=5:release=60"
    elif voice_fx == "ghost":
        af = "highpass=f=75,aecho=0.8:0.7:45|90:0.35|0.2"
    else:
        af = "highpass=f=75"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src_wav),
        "-af",
        af,
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True)


def _format_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000.0))
    hrs, rem = divmod(ms, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def build_audio_and_timeline(
    episode: Episode,
    build_dir: Path,
    assets_root: Path,
    mode: str = "full",
    tts_backend: str = "edge-tts",
) -> Dict:
    """Synthesize dialogue, run Rhubarb phonetic cues, assemble timeline.json + SRT + 3-layer master_audio.wav."""
    build_dir.mkdir(parents=True, exist_ok=True)
    voice_raw_dir = build_dir / "voices_raw"
    voice_fx_dir = build_dir / "voices_fx"
    cues_dir = build_dir / "mouth_cues"
    for d in (voice_raw_dir, voice_fx_dir, cues_dir):
        d.mkdir(parents=True, exist_ok=True)

    sfx_dir = assets_root / "sfx"
    ensure_starter_sfx(sfx_dir)

    selected_shots: List[Shot] = [s for s in episode.shots if s.smoke_test] if mode == "smoke" else list(episode.shots)
    if not selected_shots:
        raise ValueError(f"No shots selected for mode='{mode}'")

    # 1. Synthesize each shot line & run Rhubarb phonetic lip-sync for on-screen characters
    timeline_shots: List[Dict] = []
    cur_sec = 0.0
    srt_lines: List[str] = []

    for idx, shot in enumerate(selected_shots, start=1):
        raw_wav = voice_raw_dir / f"{shot.shot_id}.wav"
        fx_wav = voice_fx_dir / f"{shot.shot_id}.wav"

        if tts_backend == "pregenerated" and raw_wav.exists():
            from audio_pipeline.tts_engine import read_wav_duration
            speech_dur = read_wav_duration(raw_wav)
        else:
            _, speech_dur = synthesize_line(shot.text, shot.speaker, raw_wav, backend="offline" if tts_backend == "pregenerated" else tts_backend)
        _apply_vocal_fx_ffmpeg(raw_wav, fx_wav, shot.voice_fx)

        # Skip Rhubarb for narrator / off-screen lines
        on_screen_ids = {c.char_id for c in shot.characters}
        if shot.speaker not in ("narrator", "none") and shot.speaker in on_screen_ids:
            extract_mouth_cues(raw_wav, cues_dir / f"{shot.shot_id}.json", text=shot.text)

        shot_dur = shot.pause_before + speech_dur + shot.pause_after
        start_sec = cur_sec
        end_sec = cur_sec + shot_dur
        start_frame = int(round(start_sec * episode.fps))
        end_frame = int(round(end_sec * episode.fps))
        if end_frame <= start_frame:
            end_frame = start_frame + 2

        timeline_shots.append(
            {
                "shot_id": shot.shot_id,
                "act": shot.act,
                "set_id": shot.set_id,
                "speaker": shot.speaker,
                "ambience": shot.ambience,
                "start_sec": round(start_sec, 4),
                "end_sec": round(end_sec, 4),
                "speech_start_sec": round(start_sec + shot.pause_before, 4),
                "speech_dur_sec": round(speech_dur, 4),
                "start_frame": start_frame,
                "end_frame": end_frame,
                "voice_fx_wav": str(fx_wav.relative_to(build_dir)),
            }
        )

        if shot.text:
            srt_lines.append(
                f"{idx}\n{_format_srt_time(start_sec + shot.pause_before)} --> {_format_srt_time(start_sec + shot.pause_before + speech_dur)}\n{shot.text}\n"
            )
        cur_sec = end_sec

    total_frames = timeline_shots[-1]["end_frame"]
    total_dur = total_frames / float(episode.fps)

    timeline = {
        "episode_id": episode.episode_id,
        "mode": mode,
        "tts_backend": tts_backend,
        "fps": episode.fps,
        "internal_fps": episode.internal_fps,
        "width": episode.width,
        "height": episode.height,
        "total_duration_sec": round(total_dur, 4),
        "total_frames": total_frames,
        "shot_count": len(timeline_shots),
        "shots": timeline_shots,
    }

    with (build_dir / "timeline.json").open("w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)

    (build_dir / f"{episode.episode_id}.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    # 2. Assemble 3 stems in exact sample sync: voice_stem.wav, ambience_stem.wav, sfx_stem.wav
    total_samples = int(round(total_dur * SAMPLE_RATE))
    voice_buf = np.zeros(total_samples, dtype=np.float32)
    amb_buf = np.zeros(total_samples, dtype=np.float32)
    sfx_buf = np.zeros(total_samples, dtype=np.float32)

    amb_cache: Dict[str, np.ndarray] = {}
    sfx_cache: Dict[str, np.ndarray] = {}

    def get_wav(cache: Dict[str, np.ndarray], name: str) -> np.ndarray:
        if name not in cache:
            p = sfx_dir / f"{name}.wav"
            if not p.exists():
                cache[name] = np.zeros(SAMPLE_RATE, dtype=np.float32)
            else:
                cache[name] = _read_mono_float(p)
        return cache[name]

    shot_map = {s.shot_id: s for s in selected_shots}
    xfade_n = int(0.35 * SAMPLE_RATE)

    for entry in timeline_shots:
        shot = shot_map[entry["shot_id"]]
        # Layer 1: Voice
        v_data = _read_mono_float(build_dir / entry["voice_fx_wav"])
        v_start = int(round(entry["speech_start_sec"] * SAMPLE_RATE))
        v_end = min(total_samples, v_start + len(v_data))
        if v_end > v_start:
            voice_buf[v_start:v_end] += v_data[: v_end - v_start]

        # Layer 2: Continuous ambience bed with smooth crossfade
        if shot.ambience != "silence":
            bed = get_wav(amb_cache, shot.ambience)
            a0 = int(round(entry["start_sec"] * SAMPLE_RATE))
            a1 = min(total_samples, int(round(entry["end_sec"] * SAMPLE_RATE)) + xfade_n)
            seg_len = a1 - a0
            if seg_len > 0 and len(bed) > 0:
                reps = (seg_len // len(bed)) + 2
                tiled = np.tile(bed, reps)[:seg_len].copy()
                fade = min(xfade_n, seg_len // 3)
                if fade > 0:
                    tiled[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    tiled[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                amb_buf[a0:a1] += tiled * 0.42

        # Layer 3: Timed spot Foley & horror stingers
        for trig in shot.sfx:
            s_data = get_wav(sfx_cache, trig.sfx_id)
            s0 = int(round((entry["start_sec"] + trig.offset_sec) * SAMPLE_RATE))
            s1 = min(total_samples, s0 + len(s_data))
            if s1 > s0 and s0 >= 0:
                sfx_buf[s0:s1] += s_data[: s1 - s0] * float(trig.volume) * 0.65

    voice_stem = build_dir / "voice_stem.wav"
    bed_stem = build_dir / "bed_stem.wav"
    master_wav = build_dir / "master_audio.wav"

    write_mono_wav(voice_stem, voice_buf, SAMPLE_RATE)
    write_mono_wav(bed_stem, np.clip(amb_buf + sfx_buf, -0.95, 0.95), SAMPLE_RATE)

    # 3. FFmpeg sidechaincompress ducking (~12 dB drop on bed during speech) + -14 LUFS mastering
    filter_complex = (
        "[0:a]asplit=2[vox_sc][vox_mix];"
        "[1:a][vox_sc]sidechaincompress=threshold=0.025:ratio=6:attack=25:release=320:makeup=1[bed_ducked];"
        "[vox_mix][bed_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=8[out]"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(voice_stem),
        "-i",
        str(bed_stem),
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-c:a",
        "pcm_s16le",
        str(master_wav),
    ]
    subprocess.run(cmd, check=True)
    print(
        f"[audio_mixer] Built {mode} timeline ({len(timeline_shots)} shots, {total_dur:.2f}s, {total_frames} frames) -> {master_wav}"
    )
    return timeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Build audio-first timeline, Rhubarb cues, and -14 LUFS horror mix.")
    parser.add_argument("--episode", required=True, help="Path to episode.json")
    parser.add_argument("--mode", choices=["full", "smoke"], default="full")
    parser.add_argument("--tts-backend", choices=["edge-tts", "gemini", "elevenlabs", "offline", "pregenerated"], default="edge-tts")
    parser.add_argument("--build-dir", required=True, help="Output build directory")
    parser.add_argument("--assets-dir", default=str(REPO_ROOT / "assets"), help="Assets root directory")
    args = parser.parse_args()

    ep = load_episode(args.episode)
    build_audio_and_timeline(
        episode=ep,
        build_dir=Path(args.build_dir),
        assets_root=Path(args.assets_dir),
        mode=args.mode,
        tts_backend=args.tts_backend,
    )


if __name__ == "__main__":
    main()
