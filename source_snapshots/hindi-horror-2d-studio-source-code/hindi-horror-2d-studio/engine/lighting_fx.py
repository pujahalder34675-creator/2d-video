"""Vectorized NumPy night horror lighting, flickering bulbs, headlights, torch sweep, 2-layer fog, grain & vignette."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .schema import LightEmitter


class LightingFX:
    """Precomputes reusable 2D coordinate grids, seamless fog tiles, and vignette for fast CPU lighting."""

    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.width = width
        self.height = height

        # Compute lighting masks at half-resolution (960x540) then upsample for 4x faster CPU throughput
        self.lw = width // 2
        self.lh = height // 2
        yy, xx = np.mgrid[0 : self.lh, 0 : self.lw].astype(np.float32)
        self.xx = xx * 2.0
        self.yy = yy * 2.0

        # Precompute subtle dark cinematic edge vignette at half-res
        nx = (xx / (self.lw - 1.0)) * 2.0 - 1.0
        ny = (yy / (self.lh - 1.0)) * 2.0 - 1.0
        r2 = nx * nx + ny * ny
        vig = np.clip(1.0 - 0.42 * np.maximum(0.0, r2 - 0.35), 0.38, 1.0).astype(np.float32)
        self.vignette = vig[:, :, None]

        # Precompute 2 seamless horizontal fog layers (low-frequency deterministic Perlin-like sum of sines)
        self.fog_layer_1 = self._build_fog_tile(seed=101, freq_x=2, freq_y=3)
        self.fog_layer_2 = self._build_fog_tile(seed=202, freq_x=4, freq_y=5)

        # Precompute deterministic film grain pool (8 frames cycled deterministically)
        rng = np.random.default_rng(2026)
        self.grain_pool = [
            rng.normal(0.0, 4.2, size=(height, width, 1)).astype(np.float32)
            for _ in range(8)
        ]

    def _build_fog_tile(self, seed: int, freq_x: int, freq_y: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        y = np.linspace(0.0, 2.0 * math.pi, self.lh, endpoint=False, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 2.0 * math.pi, self.lw, endpoint=False, dtype=np.float32)[None, :]
        acc = np.zeros((self.lh, self.lw), dtype=np.float32)
        for k in range(1, 5):
            px = float(rng.uniform(0, 2 * math.pi))
            py = float(rng.uniform(0, 2 * math.pi))
            acc += (1.0 / k) * np.sin(x * freq_x * k + px) * np.cos(y * freq_y * k + py)
        acc = (acc - acc.min()) / max(1e-5, (acc.max() - acc.min()))
        # Concentrate fog more in the lower 60% of the frame (ground mist)
        ground_bias = np.linspace(0.18, 1.0, self.lh, dtype=np.float32)[:, None] ** 1.3
        return (acc * ground_bias).astype(np.float32)

    @staticmethod
    def _upsample_mask(mask_half: np.ndarray, width: int, height: int) -> np.ndarray:
        """Fast 2x nearest/repeat upsample (smooth masks already have soft gradients)."""
        if mask_half.ndim == 2:
            return np.repeat(np.repeat(mask_half, 2, axis=0), 2, axis=1)[:height, :width]
        return np.repeat(np.repeat(mask_half, 2, axis=0), 2, axis=1)[:height, :width, :]

    def apply(
        self,
        frame_rgba: Image.Image,
        lights: List[LightEmitter],
        t_shot: float,
        t_global: float,
        frame_idx: int,
        night_strength: float = 0.72,
        fog_density: float = 0.35,
        prop_anchors: Optional[Dict[str, Tuple[float, float, int]]] = None,
        wind_strength: float = 0.0,
        prop_light_mult: Optional[Dict[str, float]] = None,
    ) -> Image.Image:
        """Apply night shadow tint, dynamic lights, 2-layer fog, vignette, and film grain."""
        rgb = np.asarray(frame_rgba.convert("RGB"), dtype=np.float32)
        prop_anchors = prop_anchors or {}
        prop_light_mult = prop_light_mult or {}

        # 1. Night multiply grade (#0b162c normalized = [0.043, 0.086, 0.173])
        night_tint = np.array([0.46, 0.52, 0.66], dtype=np.float32)
        # Blend between neutral (1,1,1) and deep indigo/teal night tint
        base_mul = (1.0 - night_strength) * 1.0 + night_strength * night_tint
        light_mul = np.broadcast_to(base_mul[None, None, :], (self.lh, self.lw, 3)).copy()
        additive = np.zeros((self.lh, self.lw, 3), dtype=np.float32)

        for idx, em in enumerate(lights):
            lx, ly = em.x, em.y
            facing = 1
            if em.attach_prop and em.attach_prop in prop_anchors:
                ax, ay, facing = prop_anchors[em.attach_prop]
                lx = ax + em.x * facing
                ly = ay + em.y

            col = np.array(em.color, dtype=np.float32) / 255.0

            if em.type == "bulb_flicker":
                # Sinusoidal + deterministic pseudo-random horror flicker
                flicker_mod = 1.0
                if em.flicker > 0.0:
                    f_wave = (
                        math.sin(t_global * 19.0 + idx * 3.1) * 0.35
                        + math.sin(t_global * 47.0 + idx * 7.3) * 0.25
                        + math.sin(t_global * 7.5) * 0.4
                    )
                    # Occasional brief dip
                    dip = 0.32 if ((int(t_global * 12) + idx * 5) % 29 == 0) else 1.0
                    flicker_mod = max(0.25, min(1.15, (1.0 - em.flicker * 0.45) + em.flicker * 0.45 * f_wave)) * dip
                dx = self.xx - lx
                dy = self.yy - ly
                dist2 = (dx * dx + dy * dy) / max(1.0, em.radius * em.radius)
                falloff = np.exp(-dist2 * 1.8) * em.intensity * flicker_mod
                # Cut through night darkness & add warm tungsten glow
                light_mul += falloff[:, :, None] * (1.0 - base_mul[None, None, :]) * 1.15
                additive += falloff[:, :, None] * col[None, None, :] * 46.0

            elif em.type == "headlights":
                # Twin-cone forward beams from vehicle front
                dx = (self.xx - lx) * facing
                dy = self.yy - ly
                cone_mask = np.where(dx > -20.0, 1.0, 0.0).astype(np.float32)
                dist = np.maximum(1.0, dx)
                half_width = 36.0 + dist * 0.24
                beam = np.exp(-((dy / half_width) ** 2) * 1.6) * np.exp(-dist / max(80.0, em.radius)) * cone_mask
                hl_mult = prop_light_mult.get(em.attach_prop, 1.0) if em.attach_prop else 1.0
                beam = np.clip(beam * em.intensity * hl_mult, 0.0, 1.2)
                light_mul += beam[:, :, None] * 0.95
                additive += beam[:, :, None] * col[None, None, :] * 95.0

            elif em.type == "torch_sweep":
                # Sweeping flashlight beam across ground or close-up letter/notes
                sweep_x = lx + math.sin(t_shot * 1.35 + idx) * em.sweep_range_px
                sweep_y = ly + math.cos(t_shot * 0.9 + idx) * (em.sweep_range_px * 0.28)
                dx = self.xx - sweep_x
                dy = self.yy - sweep_y
                dist2 = (dx * dx + dy * dy) / max(1.0, em.radius * em.radius)
                spot = np.exp(-dist2 * 2.2) * em.intensity
                light_mul += spot[:, :, None] * (1.15 - base_mul[None, None, :])
                additive += spot[:, :, None] * col[None, None, :] * 58.0

            elif em.type == "moonlight":
                dx = self.xx - lx
                dy = self.yy - ly
                dist2 = (dx * dx + dy * dy) / max(1.0, em.radius * em.radius)
                glow = np.exp(-dist2 * 1.4) * em.intensity
                light_mul += glow[:, :, None] * 0.45
                additive += glow[:, :, None] * col[None, None, :] * 30.0

        # Apply vignette to half-res light multiplier
        light_mul = np.clip(light_mul, 0.0, 1.35) * self.vignette

        # Upsample lighting to full 1920x1080 and apply
        full_mul = self._upsample_mask(light_mul, self.width, self.height)
        full_add = self._upsample_mask(additive, self.width, self.height)
        out = rgb * full_mul + full_add

        # 2. 2-layer seamless scrolling fog/mist
        if fog_density > 0.01:
            s1 = int(t_global * 22.0) % self.lw
            s2 = int(-t_global * 11.0) % self.lw
            f1 = np.roll(self.fog_layer_1, s1, axis=1)
            f2 = np.roll(self.fog_layer_2, s2, axis=1)
            fog_half = np.clip((f1 * 0.6 + f2 * 0.4) * fog_density * 0.65, 0.0, 0.55)
            fog_full = self._upsample_mask(fog_half, self.width, self.height)[:, :, None]
            fog_color = np.array([150.0, 172.0, 196.0], dtype=np.float32)
            out = out * (1.0 - fog_full) + fog_color * fog_full


        # 2b. Dramatic storm rain streaks, blowing dark leaves, and distant lightning when wind_strength >= 1.4
        if wind_strength >= 1.4:
            # Periodic distant lightning flash illuminating sky & trees
            cycle = t_global % 5.8
            if 0.0 <= cycle < 0.14 or 0.22 <= cycle < 0.30:
                flash = 62.0 if cycle < 0.14 else 38.0
                out += np.array([flash * 0.78, flash * 0.88, flash * 1.0], dtype=np.float32)

        # 3. Lightweight deterministic film grain
        grain = self.grain_pool[frame_idx % len(self.grain_pool)]
        out = np.clip(out + grain, 0.0, 255.0).astype(np.uint8)
        img_out = Image.fromarray(out, mode="RGB")
        if wind_strength >= 1.4:
            from PIL import ImageDraw
            rd = ImageDraw.Draw(img_out, "RGBA")
            # 70 fast slanted storm rain streaks sweeping right-to-left in the wind
            for k in range(70):
                rx = int((k * 197 + t_global * -1450 + (k % 7) * 83) % (self.width + 240)) - 120
                ry = int((k * 131 + t_global * 1650 + (k % 5) * 67) % (self.height + 160)) - 80
                length = 34 + (k % 4) * 14
                rd.line([(rx, ry), (rx - int(length * 0.65), ry + length)], fill=(195, 215, 238, 115), width=2)
            # 18 blowing dark storm leaves flying across the trees & headlights
            for k in range(18):
                lx = int((k * 263 + t_global * -(520 + (k % 4) * 140)) % (self.width + 200)) - 100
                ly = int((120 + (k * 97) % 720 + math.sin(t_global * 5.0 + k) * 48))
                rd.ellipse((lx - 9, ly - 4, lx + 9, ly + 4), fill=(18, 28, 22, 215))
        return img_out
