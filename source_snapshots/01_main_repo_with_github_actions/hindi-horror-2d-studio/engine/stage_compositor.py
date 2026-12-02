"""3-layer stage compositor: bg.png -> swaying mid_foliage.png -> characters/props -> fg_mask.png."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def apply_wind_shear(img_arr: np.ndarray, t: float, strength: float = 1.0) -> Image.Image:
    """Vectorized horizontal sinusoidal wind sway for transparent foliage layers."""
    if strength <= 0.01:
        return Image.fromarray(img_arr, mode="RGBA")
    h, w, _ = img_arr.shape
    # Stronger sway near top of trees, anchored near bottom (ground)
    y_norm = np.linspace(1.0, 0.0, h, dtype=np.float32)
    shifts = np.round(
        (np.sin(t * 1.9 + y_norm * 4.2) * 7.5 + np.sin(t * 3.1 + y_norm * 2.0) * 3.0)
        * (y_norm ** 1.4)
        * strength
    ).astype(np.int32)

    out = np.zeros_like(img_arr)
    xs = np.arange(w, dtype=np.int32)
    # Vectorized row-wise shifted indexing
    src_x = np.clip(xs[None, :] - shifts[:, None], 0, w - 1)
    rows = np.arange(h, dtype=np.int32)[:, None]
    out = img_arr[rows, src_x]
    return Image.fromarray(out, mode="RGBA")



def apply_canopy_wind_sway(bg_img: Image.Image, t: float, strength: float = 1.0, ground_y: int = 770) -> Image.Image:
    """Vectorized storm-wind sway on upper tree canopy (y < ground_y) while keeping road/ground rock-solid."""
    if strength <= 0.05:
        return bg_img.copy()
    arr = np.asarray(bg_img, dtype=np.uint8)
    h, w, _ = arr.shape
    gy = min(h, ground_y)
    out = arr.copy()
    y_norm = np.linspace(1.0, 0.0, gy, dtype=np.float32)
    shifts = np.round(
        (np.sin(t * 2.8 + y_norm * 4.5) * 34.0 + np.sin(t * 5.1 + y_norm * 2.2) * 14.0) * (0.7 + 0.35 * np.sin(t * 1.1))
        * (y_norm ** 1.25)
        * strength
    ).astype(np.int32)
    xs = np.arange(w, dtype=np.int32)
    src_x = np.clip(xs[None, :] - shifts[:, None], 0, w - 1)
    rows = np.arange(gy, dtype=np.int32)[:, None]
    out[:gy] = arr[rows, src_x]
    return Image.fromarray(out, mode="RGBA")


class StageSet:
    """Loaded 3-layer set assets for a single location."""

    def __init__(self, set_dir: Path, size: Tuple[int, int] = (1920, 1080)) -> None:
        self.set_dir = set_dir
        self.size = size
        bg_path = set_dir / "bg.png"
        if not bg_path.exists():
            raise FileNotFoundError(f"Missing set backdrop: {bg_path}")
        bg = Image.open(bg_path).convert("RGBA")
        if bg.size != size:
            bg = bg.resize(size, Image.Resampling.BILINEAR)
        self.bg: Image.Image = bg

        mid_path = set_dir / "mid_foliage.png"
        self.mid_arr: Optional[np.ndarray] = None
        if mid_path.exists():
            mid = Image.open(mid_path).convert("RGBA")
            if mid.size != size:
                mid = mid.resize(size, Image.Resampling.BILINEAR)
            self.mid_arr = np.array(mid, dtype=np.uint8)

        fg_path = set_dir / "fg_mask.png"
        self.fg_mask: Optional[Image.Image] = None
        if fg_path.exists():
            fg = Image.open(fg_path).convert("RGBA")
            if fg.size != size:
                fg = fg.resize(size, Image.Resampling.BILINEAR)
            self.fg_mask = fg


class StageCompositor:
    """Caches sets and composites 3-layer depth scenes with foreground occlusion."""

    def __init__(self, assets_root: Path, size: Tuple[int, int] = (1920, 1080)) -> None:
        self.assets_root = assets_root
        self.size = size
        self._sets: Dict[str, StageSet] = {}

    def get_set(self, set_id: str) -> StageSet:
        if set_id not in self._sets:
            self._sets[set_id] = StageSet(self.assets_root / "sets" / set_id, self.size)
        return self._sets[set_id]

    def compose(
        self,
        set_id: str,
        t_global: float,
        wind_strength: float,
        drawables: List[Tuple[int, Image.Image, Tuple[int, int]]],
    ) -> Image.Image:
        """Composite bg -> mid_foliage -> sorted (z_index, sprite, (x, y)) -> fg_mask."""
        stage = self.get_set(set_id)
        if stage.mid_arr is None and set_id in ('forest_road', 'kalakankar_muhana', 'kirana_store_exterior', 'graveyard_gate_night') and wind_strength > 0.5:
            canvas = apply_canopy_wind_sway(stage.bg, t_global, wind_strength, ground_y=775)
        else:
            canvas = stage.bg.copy()

        if stage.mid_arr is not None:
            foliage = apply_wind_shear(stage.mid_arr, t_global, wind_strength)
            canvas.alpha_composite(foliage)

        # Sort characters and props by z_index ascending
        for _, sprite, (px, py) in sorted(drawables, key=lambda item: item[0]):
            canvas.alpha_composite(sprite, dest=(px, py))

        # Foreground occlusion layer (shop counter, iron haveli gate bars, cab frame)
        if stage.fg_mask is not None:
            canvas.alpha_composite(stage.fg_mask)

        return canvas
