"""Camera framing presets (wide, medium, closeup_char, ots, prop_closeup), Ken Burns drift & jump-scare shake."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from PIL import Image

from .schema import CameraSpec, Shot


class CameraEngine:
    """Applies cinematic framing, smooth Ken Burns drift, and damped horror camera shake."""

    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.width = width
        self.height = height

    def _resolve_preset(self, shot: Shot) -> Tuple[float, float, float]:
        """Return (zoom, center_x, center_y) for the shot's camera preset."""
        preset = shot.camera.preset
        cx, cy = self.width / 2.0, self.height / 2.0
        zoom = 1.0

        if preset == "wide":
            return 1.0, cx, cy
        if preset == "medium":
            return 1.18, cx, cy + 20.0
        if preset == "prop_closeup":
            if shot.props:
                p = shot.props[0]
                return 1.25, p.x, p.y
            return 1.25, cx, cy
        if preset.startswith("closeup_char:"):
            target_id = preset.split(":", 1)[1]
            for c in shot.characters:
                if c.char_id == target_id:
                    return 1.55, c.x, max(320.0, c.y - 440.0 * c.scale)
            return 1.45, cx, cy - 80.0
        if preset.startswith("ots:"):
            target_id = preset.split(":", 1)[1]
            for c in shot.characters:
                if c.char_id == target_id:
                    return 1.32, c.x - 90.0 * c.facing, max(380.0, c.y - 250.0 * c.scale)
            return 1.3, cx, cy - 40.0
        return zoom, cx, cy

    def apply(
        self,
        frame: Image.Image,
        shot: Shot,
        t_shot: float,
        shot_duration: float,
    ) -> Image.Image:
        zoom, cx, cy = self._resolve_preset(shot)
        progress = max(0.0, min(1.0, t_shot / max(0.01, shot_duration)))
        # Smoothstep easing for Ken Burns
        ease = progress * progress * (3.0 - 2.0 * progress)

        kb = shot.camera.ken_burns
        if kb:
            z0 = float(kb.get("zoom_start", zoom))
            z1 = float(kb.get("zoom_end", zoom * 1.05))
            zoom = z0 + (z1 - z0) * ease
            cx += float(kb.get("pan_x_start", 0.0)) + (float(kb.get("pan_x_end", 0.0)) - float(kb.get("pan_x_start", 0.0))) * ease
            cy += float(kb.get("pan_y_start", 0.0)) + (float(kb.get("pan_y_end", 0.0)) - float(kb.get("pan_y_start", 0.0))) * ease
        else:
            # Subtle cinematic breathing drift so no shot is completely static
            zoom *= 1.0 + 0.025 * ease

        # Damped horror jump-scare shake
        shake_dx, shake_dy = 0.0, 0.0
        if shot.camera.shake_at is not None:
            dt = t_shot - shot.camera.shake_at
            if 0.0 <= dt <= shot.camera.shake_duration:
                decay = math.exp(-dt * 6.5)
                amp = shot.camera.shake_intensity * decay
                shake_dx = math.sin(dt * 78.0) * amp
                shake_dy = math.cos(dt * 95.0) * amp * 0.75

        zoom = max(1.0, zoom)
        crop_w = self.width / zoom
        crop_h = self.height / zoom

        # Clamp crop center inside frame bounds
        half_w = crop_w / 2.0
        half_h = crop_h / 2.0
        cx = max(half_w, min(self.width - half_w, cx + shake_dx))
        cy = max(half_h, min(self.height - half_h, cy + shake_dy))

        left = cx - half_w
        top = cy - half_h
        right = cx + half_w
        bottom = cy + half_h

        if abs(zoom - 1.0) < 1e-3 and abs(shake_dx) < 0.5 and abs(shake_dy) < 0.5:
            return frame

        cropped = frame.crop((int(round(left)), int(round(top)), int(round(right)), int(round(bottom))))
        return cropped.resize((self.width, self.height), Image.Resampling.BILINEAR)
