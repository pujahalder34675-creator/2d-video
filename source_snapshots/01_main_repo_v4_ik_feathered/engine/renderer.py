"""Frame renderer with per-worker caching, 12 FPS internal ("on twos") -> 24 FPS H.264 FFmpeg pipe."""

from __future__ import annotations

import json
import multiprocessing as mp
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

from .camera import CameraEngine
from .lighting_fx import LightingFX
from .rig_engine import RigCache, lookup_viseme
from .schema import Episode, Shot
from .stage_compositor import StageCompositor
from .vehicle_props import PropEngine


class WorkerContext:
    """Per-process cached rendering context."""

    def __init__(self, assets_root: Path, width: int, height: int) -> None:
        self.rigs = RigCache(assets_root)
        self.stage = StageCompositor(assets_root, (width, height))
        self.props = PropEngine(assets_root)
        self.lighting = LightingFX(width, height)
        self.camera = CameraEngine(width, height)


_WORKER_CTX: Optional[WorkerContext] = None
_WORKER_EPISODE: Optional[Episode] = None
_WORKER_CUES: Dict[str, List[Dict]] = {}


def _init_worker(assets_root_str: str, width: int, height: int, episode: Episode, cues_map: Dict[str, List[Dict]]) -> None:
    global _WORKER_CTX, _WORKER_EPISODE, _WORKER_CUES
    _WORKER_CTX = WorkerContext(Path(assets_root_str), width, height)
    _WORKER_EPISODE = episode
    _WORKER_CUES = cues_map


def render_single_frame(
    ctx: WorkerContext,
    shot: Shot,
    t_shot: float,
    t_global: float,
    shot_duration: float,
    frame_idx: int,
    mouth_cues: Optional[List[Dict]] = None,
) -> Image.Image:
    """Render one complete 1920x1080 RGB frame for `shot` at timestamp `t_shot`."""
    drawables: List[Tuple[int, Image.Image, Tuple[int, int]]] = []
    prop_anchors: Dict[str, Tuple[float, float, int]] = {}

    # 1. Props & vehicles
    for prop in shot.props:
        sprite, pos, anchor = ctx.props.render_prop(prop, t_shot, t_global)
        drawables.append((prop.z_index, sprite, pos))
        prop_anchors[prop.prop_id] = anchor

    # 2. Characters (active-speaker lip-sync only on speaking character)
    t_audio = t_shot - shot.pause_before
    active_viseme = lookup_viseme(mouth_cues, t_audio)
    for char in shot.characters:
        rig = ctx.rigs.get(char.char_id)
        is_speaking = (shot.speaker == char.char_id) and (t_audio >= 0.0)
        sprite, pos = rig.render_pose(
            placement=char,
            t_shot=t_shot,
            t_global=t_global,
            viseme=active_viseme if is_speaking else "X",
            is_speaking=is_speaking,
            shot_duration=shot_duration,
        )
        drawables.append((char.z_index, sprite, pos))

    # 3. 3-layer stage composition (bg -> mid_foliage -> characters/props -> fg_mask)
    composed = ctx.stage.compose(shot.set_id, t_global, shot.wind_strength, drawables)

    # 4. Night lighting, flickering bulbs, headlights, torch sweep, 2-layer fog, grain & vignette
    lit = ctx.lighting.apply(
        composed,
        lights=shot.lights,
        t_shot=t_shot,
        t_global=t_global,
        frame_idx=frame_idx,
        night_strength=shot.night_strength,
        fog_density=shot.fog_density,
        prop_anchors=prop_anchors,
        wind_strength=shot.wind_strength,
        prop_light_mult=ctx.props.light_mult,
    )

    # 5. Cinematic camera framing, Ken Burns drift, jump-scare shake
    final_frame = ctx.camera.apply(lit, shot, t_shot, shot_duration)
    return final_frame


def _worker_render_task(task: Tuple[int, int, float, float, float]) -> Tuple[int, bytes]:
    """Worker entrypoint returning (internal_frame_idx, raw_rgb_bytes)."""
    internal_idx, shot_idx, t_shot, t_global, shot_dur = task
    assert _WORKER_CTX is not None and _WORKER_EPISODE is not None
    shot = _WORKER_EPISODE.shots[shot_idx]
    cues = _WORKER_CUES.get(shot.shot_id)
    img = render_single_frame(_WORKER_CTX, shot, t_shot, t_global, shot_dur, internal_idx, cues)
    return internal_idx, img.tobytes()


def render_frame_range_to_mp4(
    episode: Episode,
    timeline: Dict,
    assets_root: Path,
    mouth_cues_dir: Path,
    out_mp4: Path,
    start_frame_24: int,
    end_frame_24: int,
    workers: int = 2,
    crf: int = 20,
    preset: str = "veryfast",
) -> None:
    """Render output frame range [start_frame_24, end_frame_24) at 12 FPS on twos -> 24 FPS H.264 MP4."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps_out = episode.fps
    fps_in = episode.internal_fps
    repeat_factor = max(1, fps_out // fps_in)

    # Map shot_id -> index in episode.shots
    shot_index_map = {s.shot_id: idx for idx, s in enumerate(episode.shots)}

    # Load Rhubarb mouth cues into memory for fast worker sharing
    cues_map: Dict[str, List[Dict]] = {}
    if mouth_cues_dir.exists():
        for p in mouth_cues_dir.glob("*.json"):
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
                cues_map[p.stem] = data.get("mouthCues", [])

    # Build lookup of shot timeline entries
    tl_shots = timeline["shots"]

    def find_shot_entry(f24: int) -> Dict:
        for entry in tl_shots:
            if entry["start_frame"] <= f24 < entry["end_frame"]:
                return entry
        return tl_shots[-1]

    # Build internal-FPS tasks (step by repeat_factor so 12 FPS animates cleanly on twos at 24 FPS)
    tasks: List[Tuple[int, int, float, float, float]] = []
    frame_repeats: List[int] = []
    f24 = start_frame_24
    while f24 < end_frame_24:
        rep = min(repeat_factor, end_frame_24 - f24)
        entry = find_shot_entry(f24)
        shot_idx = shot_index_map[entry["shot_id"]]
        t_global = f24 / float(fps_out)
        t_shot = max(0.0, t_global - float(entry["start_sec"]))
        shot_dur = max(0.05, float(entry["end_sec"]) - float(entry["start_sec"]))
        tasks.append((f24, shot_idx, t_shot, t_global, shot_dur))
        frame_repeats.append(rep)
        f24 += rep

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{episode.width}x{episode.height}",
        "-r",
        str(fps_out),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        if workers <= 1:
            ctx = WorkerContext(assets_root, episode.width, episode.height)
            for (f_idx, s_idx, t_s, t_g, s_dur), rep in zip(tasks, frame_repeats):
                shot = episode.shots[s_idx]
                img = render_single_frame(ctx, shot, t_s, t_g, s_dur, f_idx, cues_map.get(shot.shot_id))
                raw = img.tobytes()
                for _ in range(rep):
                    proc.stdin.write(raw)
        else:
            with mp.Pool(
                processes=workers,
                initializer=_init_worker,
                initargs=(str(assets_root), episode.width, episode.height, episode, cues_map),
            ) as pool:
                for (_, raw), rep in zip(pool.imap(_worker_render_task, tasks, chunksize=4), frame_repeats):
                    for _ in range(rep):
                        proc.stdin.write(raw)
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed with exit code {ret} for {out_mp4}")
