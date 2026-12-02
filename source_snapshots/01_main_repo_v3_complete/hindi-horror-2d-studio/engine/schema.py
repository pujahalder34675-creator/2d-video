"""Strict dataclass and JSON schema validator for episode.json files."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VALID_EXPRESSIONS = {"neutral", "blink", "angry", "scared", "shocked"}
VALID_HAND_POSES = {"open", "point", "grip_phone", "hold_torch", "fist"}
VALID_LIGHT_TYPES = {"bulb_flicker", "headlights", "torch_sweep", "moonlight"}
VALID_VOICE_FX = {"clean", "telephone", "ghost", "narrator"}
VALID_AMBIENCE = {"kirana_night", "forest_wind", "haveli_dread", "silence"}

ASCII_DIGIT_RE = re.compile(r"[0-9]")


@dataclass
class CharacterPlacement:
    char_id: str
    x: float = 960.0
    y: float = 980.0
    scale: float = 1.0
    facing: int = 1  # 1 = right, -1 = left
    z_index: int = 10
    lean: float = 0.0
    nod: float = 0.0
    breathing: float = 1.0
    walk: float = 0.0  # walk cycle speed (0 = standing)
    walk_dx: float = 0.0  # horizontal travel in pixels over shot duration
    expression: str = "neutral"
    hand_pose: str = "open"
    targets: Dict[str, Optional[Tuple[float, float]]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CharacterPlacement":
        if not isinstance(data, dict) or "char_id" not in data:
            raise ValueError(f"CharacterPlacement missing 'char_id': {data}")
        expr = str(data.get("expression", "neutral"))
        if expr not in VALID_EXPRESSIONS:
            raise ValueError(f"Invalid expression '{expr}'. Must be one of {VALID_EXPRESSIONS}")
        hand_pose = str(data.get("hand_pose", "open"))
        if hand_pose not in VALID_HAND_POSES:
            raise ValueError(f"Invalid hand_pose '{hand_pose}'. Must be one of {VALID_HAND_POSES}")
        facing = int(data.get("facing", 1))
        if facing not in (-1, 1):
            raise ValueError(f"Invalid facing '{facing}'. Must be 1 or -1.")
        raw_targets = data.get("targets", {}) or {}
        targets: Dict[str, Optional[Tuple[float, float]]] = {}
        for k in ("near", "far"):
            v = raw_targets.get(k)
            if v is not None:
                if not (isinstance(v, (list, tuple)) and len(v) == 2):
                    raise ValueError(f"IK target '{k}' must be [x, y], got {v}")
                targets[k] = (float(v[0]), float(v[1]))
            else:
                targets[k] = None
        return cls(
            char_id=str(data["char_id"]),
            x=float(data.get("x", 960.0)),
            y=float(data.get("y", 980.0)),
            scale=float(data.get("scale", 1.0)),
            facing=facing,
            z_index=int(data.get("z_index", 10)),
            lean=float(data.get("lean", 0.0)),
            nod=float(data.get("nod", 0.0)),
            breathing=float(data.get("breathing", 1.0)),
            walk=float(data.get("walk", 0.0)),
            walk_dx=float(data.get("walk_dx", 0.0)),
            expression=expr,
            hand_pose=hand_pose,
            targets=targets,
        )


@dataclass
class PropPlacement:
    prop_id: str
    x: float = 960.0
    y: float = 820.0
    scale: float = 1.0
    facing: int = 1
    z_index: int = 15
    motion: str = "static"  # static, drive_right, drive_left, ride_right, ride_left, shake, drop
    speed_px: float = 0.0
    card_mode: bool = False
    card_text: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PropPlacement":
        if not isinstance(data, dict) or "prop_id" not in data:
            raise ValueError(f"PropPlacement missing 'prop_id': {data}")
        return cls(
            prop_id=str(data["prop_id"]),
            x=float(data.get("x", 960.0)),
            y=float(data.get("y", 820.0)),
            scale=float(data.get("scale", 1.0)),
            facing=int(data.get("facing", 1)),
            z_index=int(data.get("z_index", 15)),
            motion=str(data.get("motion", "static")),
            speed_px=float(data.get("speed_px", 0.0)),
            card_mode=bool(data.get("card_mode", False)),
            card_text=str(data.get("card_text", "")),
        )


@dataclass
class LightEmitter:
    type: str
    x: float = 960.0
    y: float = 180.0
    radius: float = 520.0
    intensity: float = 0.9
    color: Tuple[int, int, int] = (255, 205, 130)
    flicker: float = 0.0
    angle_deg: float = 0.0
    sweep_range_px: float = 420.0
    attach_prop: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LightEmitter":
        ltype = str(data.get("type", "bulb_flicker"))
        if ltype not in VALID_LIGHT_TYPES:
            raise ValueError(f"Invalid light type '{ltype}'. Must be one of {VALID_LIGHT_TYPES}")
        col = data.get("color", [255, 205, 130])
        if not (isinstance(col, (list, tuple)) and len(col) == 3):
            raise ValueError(f"Light color must be [R, G, B], got {col}")
        return cls(
            type=ltype,
            x=float(data.get("x", 960.0)),
            y=float(data.get("y", 180.0)),
            radius=float(data.get("radius", 520.0)),
            intensity=float(data.get("intensity", 0.9)),
            color=(int(col[0]), int(col[1]), int(col[2])),
            flicker=float(data.get("flicker", 0.0)),
            angle_deg=float(data.get("angle_deg", 0.0)),
            sweep_range_px=float(data.get("sweep_range_px", 420.0)),
            attach_prop=data.get("attach_prop"),
        )


@dataclass
class SFXTrigger:
    sfx_id: str
    offset_sec: float = 0.0
    volume: float = 0.85

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SFXTrigger":
        if not isinstance(data, dict) or "sfx_id" not in data:
            raise ValueError(f"SFXTrigger missing 'sfx_id': {data}")
        return cls(
            sfx_id=str(data["sfx_id"]),
            offset_sec=float(data.get("offset_sec", 0.0)),
            volume=float(data.get("volume", 0.85)),
        )


@dataclass
class CameraSpec:
    preset: str = "wide"  # wide, medium, closeup_char:<id>, ots:<id>, prop_closeup
    ken_burns: Optional[Dict[str, float]] = None  # zoom_start, zoom_end, pan_x_start, pan_x_end, pan_y_start, pan_y_end
    shake_at: Optional[float] = None
    shake_intensity: float = 18.0
    shake_duration: float = 0.6

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "CameraSpec":
        if not data:
            return cls()
        return cls(
            preset=str(data.get("preset", "wide")),
            ken_burns=data.get("ken_burns"),
            shake_at=float(data["shake_at"]) if data.get("shake_at") is not None else None,
            shake_intensity=float(data.get("shake_intensity", 18.0)),
            shake_duration=float(data.get("shake_duration", 0.6)),
        )


@dataclass
class Shot:
    shot_id: str
    act: int
    set_id: str
    speaker: str  # narrator, ram_bharose, raju, raghunath, ghost_seth, or none
    text: str
    voice_fx: str = "clean"
    ambience: str = "kirana_night"
    pause_before: float = 0.35
    pause_after: float = 0.55
    smoke_test: bool = False
    characters: List[CharacterPlacement] = field(default_factory=list)
    props: List[PropPlacement] = field(default_factory=list)
    lights: List[LightEmitter] = field(default_factory=list)
    sfx: List[SFXTrigger] = field(default_factory=list)
    camera: CameraSpec = field(default_factory=CameraSpec)
    fog_density: float = 0.35
    night_strength: float = 0.72
    wind_strength: float = 1.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Shot":
        for req in ("shot_id", "act", "set_id", "speaker", "text"):
            if req not in data:
                raise ValueError(f"Shot missing required field '{req}': {data.get('shot_id')}")
        vfx = str(data.get("voice_fx", "clean"))
        if vfx not in VALID_VOICE_FX:
            raise ValueError(f"Invalid voice_fx '{vfx}' in shot {data['shot_id']}")
        amb = str(data.get("ambience", "kirana_night"))
        if amb not in VALID_AMBIENCE:
            raise ValueError(f"Invalid ambience '{amb}' in shot {data['shot_id']}")
        chars = [CharacterPlacement.from_dict(c) for c in data.get("characters", [])]
        if len(chars) > 4:
            raise ValueError(f"Shot {data['shot_id']} has {len(chars)} characters (max 4).")
        props = [PropPlacement.from_dict(p) for p in data.get("props", [])]
        lights = [LightEmitter.from_dict(l) for l in data.get("lights", [])]
        sfx = [SFXTrigger.from_dict(s) for s in data.get("sfx", [])]
        cam = CameraSpec.from_dict(data.get("camera"))
        return cls(
            shot_id=str(data["shot_id"]),
            act=int(data["act"]),
            set_id=str(data["set_id"]),
            speaker=str(data["speaker"]),
            text=str(data["text"]).strip(),
            voice_fx=vfx,
            ambience=amb,
            pause_before=float(data.get("pause_before", 0.35)),
            pause_after=float(data.get("pause_after", 0.55)),
            smoke_test=bool(data.get("smoke_test", False)),
            characters=chars,
            props=props,
            lights=lights,
            sfx=sfx,
            camera=cam,
            fog_density=float(data.get("fog_density", 0.35)),
            night_strength=float(data.get("night_strength", 0.72)),
            wind_strength=float(data.get("wind_strength", 1.0)),
        )


@dataclass
class Episode:
    episode_id: str
    title_hi: str
    title_en: str
    fps: int
    internal_fps: int
    width: int
    height: int
    shots: List[Shot]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Episode":
        for req in ("episode_id", "title_hi", "title_en", "shots"):
            if req not in data:
                raise ValueError(f"Episode missing required field '{req}'")
        shots = [Shot.from_dict(s) for s in data["shots"]]
        if not shots:
            raise ValueError("Episode must contain at least one shot.")
        seen_ids = set()
        for s in shots:
            if s.shot_id in seen_ids:
                raise ValueError(f"Duplicate shot_id '{s.shot_id}'")
            seen_ids.add(s.shot_id)
        return cls(
            episode_id=str(data["episode_id"]),
            title_hi=str(data["title_hi"]),
            title_en=str(data["title_en"]),
            fps=int(data.get("fps", 24)),
            internal_fps=int(data.get("internal_fps", 12)),
            width=int(data.get("width", 1920)),
            height=int(data.get("height", 1080)),
            shots=shots,
            metadata=dict(data.get("metadata", {})),
        )

    def word_count(self) -> int:
        return sum(len(s.text.split()) for s in self.shots if s.text)

    def find_raw_digits(self) -> List[Tuple[str, str]]:
        bad: List[Tuple[str, str]] = []
        for s in self.shots:
            if ASCII_DIGIT_RE.search(s.text):
                bad.append((s.shot_id, s.text))
        return bad


def load_episode(path: str | Path) -> Episode:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return Episode.from_dict(raw)
