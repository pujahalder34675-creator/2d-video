"""Animated layered vehicles (pickup truck, bicycle) and horror props with crisp close-up card mode."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .schema import PropPlacement

DEVANAGARI_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in DEVANAGARI_FONTS:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


class PropEngine:
    """Loads, caches, and animates vehicles and horror props."""

    def __init__(self, assets_root: Path) -> None:
        self.assets_root = assets_root
        self._cache: Dict[str, Image.Image] = {}
        self._card_cache: Dict[str, Image.Image] = {}
        self.light_mult: Dict[str, float] = {}

    def _load_png(self, rel_path: str) -> Image.Image:
        if rel_path not in self._cache:
            p = self.assets_root / "props" / rel_path
            if not p.exists():
                raise FileNotFoundError(f"Missing prop sprite: {p}")
            self._cache[rel_path] = Image.open(p).convert("RGBA")
        return self._cache[rel_path]

    def _render_letter_card(self, text: str) -> Image.Image:
        """Render a crisp 2.5D close-up Devanagari letter + red envelope card (never blurry scaling)."""
        if text in self._card_cache:
            return self._card_cache[text]
        w, h = 1180, 740
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)

        # Red envelope peeking behind parchment letter
        d.rounded_rectangle((30, 50, 1130, 690), radius=18, fill=(138, 22, 26, 255), outline=(42, 8, 10, 255), width=6)
        d.polygon([(30, 50), (580, 290), (1130, 50)], fill=(112, 16, 20, 255), outline=(42, 8, 10, 255))

        # Aged cream letter sheet on top
        d.rounded_rectangle((110, 95, 1070, 645), radius=12, fill=(238, 224, 192, 255), outline=(68, 52, 34, 255), width=5)
        # Subtle fold crease
        d.line([(120, 370), (1060, 370)], fill=(195, 178, 145, 180), width=3)

        title_font = _load_font(42)
        body_font = _load_font(34)

        lines = text.split("\n") if text else [
            "राजू बेटा,",
            "यह सारा राशन सुबह गांव के वृद्धाश्रम में पहुंचा देना।",
            "तुम्हारी मां की दवाई के लिए पांच हजार रुपये साथ रखे हैं।",
            "— सेठ जी"
        ]
        y = 145
        for idx, line in enumerate(lines):
            font = title_font if idx == 0 else body_font
            color = (120, 18, 20, 255) if idx == 0 else (34, 24, 18, 255)
            d.text((165, y), line, font=font, fill=color)
            y += 74 if idx == 0 else 66

        self._card_cache[text] = card
        return card

    def render_prop(
        self,
        prop: PropPlacement,
        t_shot: float,
        t_global: float,
    ) -> Tuple[Image.Image, Tuple[int, int], Tuple[float, float, int]]:
        """Render a prop or vehicle and return (sprite, (top_left_x, top_left_y), anchor_info)."""
        px = prop.x
        py = prop.y
        facing = prop.facing

        def _ease_out(u: float) -> float:
            u = max(0.0, min(1.0, u))
            return 1.0 - (1.0 - u) ** 3

        def _ease_in(u: float) -> float:
            u = max(0.0, min(1.0, u))
            return u * u * u

        stall_factor = 1.0
        wheel_travel = 0.0

        if prop.motion == "drive_right":
            px += prop.speed_px * t_shot
            wheel_travel = prop.speed_px * t_shot
        elif prop.motion == "drive_left":
            px -= prop.speed_px * t_shot
            wheel_travel = prop.speed_px * t_shot
            facing = -1
        elif prop.motion == "drive_and_stall":
            # Drives in from start_x over 4.0s, brakes to a shuddering stop, engine sputters at 4.0-5.2s
            u = _ease_out(t_shot / 4.2)
            travel = prop.speed_px * 4.2 * u
            px += travel * facing
            wheel_travel = travel
            if 3.6 <= t_shot <= 5.0:
                # Violent engine sputter & brake pitch shake
                px += math.sin(t_shot * 55.0) * 6.0 * (1.0 - (t_shot - 3.6) / 1.4)
                py += math.cos(t_shot * 48.0) * 4.0 * (1.0 - (t_shot - 3.6) / 1.4)
            stall_factor = 1.0 if t_shot < 4.2 else (0.0 if t_shot > 5.2 else (1.0 if int(t_shot * 18) % 2 == 0 else 0.15))
        elif prop.motion == "start_and_speed_away":
            # Cranks & shudders for 2.2s, then roars forward and accelerates off-screen!
            if t_shot < 2.2:
                px += math.sin(t_shot * 42.0) * 4.0
                py += math.cos(t_shot * 38.0) * 3.0
                stall_factor = 0.25 if int(t_shot * 14) % 2 == 0 else 0.9
            else:
                dt = t_shot - 2.2
                travel = prop.speed_px * (dt * dt * 0.55 + dt * 0.6)
                px += travel * facing
                wheel_travel = travel
                stall_factor = 1.15
        elif prop.motion == "ride_right":
            px += prop.speed_px * t_shot
        elif prop.motion == "ride_left":
            px -= prop.speed_px * t_shot
            facing = -1
        elif prop.motion == "shake":
            px += math.sin(t_global * 38.0) * 5.0
            py += math.cos(t_global * 42.0) * 3.0
        elif prop.motion == "drop":
            py += min(120.0, 0.5 * 480.0 * (t_shot ** 2))

        if prop.prop_id == "pickup_truck":
            body = self._load_png("pickup_truck_body.png")
            wheel = self._load_png("pickup_truck_wheel.png")
            moving = prop.motion in ("drive_right", "drive_left", "drive_and_stall", "start_and_speed_away") and abs(prop.speed_px) > 1.0
            bounce = math.sin(t_global * 18.0) * 4.5 if moving else math.sin(t_global * 6.0) * 1.2
            wheel_deg = -(wheel_travel * 1.35) if moving else 0.0

            canvas = Image.new("RGBA", (body.width, body.height + 24), (0, 0, 0, 0))
            # Body with suspension bounce
            canvas.alpha_composite(body, dest=(0, int(round(8 + bounce))))
            # Rotating wheels
            w_rot = wheel.rotate(wheel_deg, resample=Image.Resampling.BILINEAR)
            for wx, wy in ((130, 222), (508, 222)):
                canvas.alpha_composite(w_rot, dest=(wx - w_rot.width // 2, wy - w_rot.height // 2))

            if facing == -1:
                canvas = ImageOps.mirror(canvas)
            if abs(prop.scale - 1.0) > 1e-3:
                nw = max(4, int(round(canvas.width * prop.scale)))
                nh = max(4, int(round(canvas.height * prop.scale)))
                canvas = canvas.resize((nw, nh), Image.Resampling.BILINEAR)

            tlx = int(round(px - canvas.width / 2.0))
            tly = int(round(py - canvas.height / 2.0))
            # Headlight anchor near front bumper
            hl_x = px + (canvas.width * 0.46) * facing
            hl_y = py + canvas.height * 0.05
            self.light_mult[prop.prop_id] = stall_factor
            return canvas, (tlx, tly), (hl_x, hl_y, facing)

        if prop.prop_id == "bicycle":
            frame = self._load_png("bicycle_frame.png")
            wheel = self._load_png("bicycle_wheel.png")
            moving = prop.motion in ("ride_right", "ride_left") and abs(prop.speed_px) > 1.0
            bounce = math.sin(t_global * 14.0) * 3.0 if moving else 0.0
            wheel_deg = -(t_shot * prop.speed_px * 1.8) if moving else 0.0

            canvas = Image.new("RGBA", (frame.width, frame.height + 16), (0, 0, 0, 0))
            w_rot = wheel.rotate(wheel_deg, resample=Image.Resampling.BILINEAR)
            for wx, wy in ((96, 176), (318, 176)):
                canvas.alpha_composite(w_rot, dest=(wx - w_rot.width // 2, wy - w_rot.height // 2))
            canvas.alpha_composite(frame, dest=(0, int(round(bounce))))

            if facing == -1:
                canvas = ImageOps.mirror(canvas)
            if abs(prop.scale - 1.0) > 1e-3:
                nw = max(4, int(round(canvas.width * prop.scale)))
                nh = max(4, int(round(canvas.height * prop.scale)))
                canvas = canvas.resize((nw, nh), Image.Resampling.BILINEAR)

            tlx = int(round(px - canvas.width / 2.0))
            tly = int(round(py - canvas.height / 2.0))
            return canvas, (tlx, tly), (px, py, facing)

        if prop.prop_id == "red_envelope" and prop.card_mode:
            sprite = self._render_letter_card(prop.card_text)
        else:
            sprite = self._load_png(f"{prop.prop_id}.png")

        if facing == -1:
            sprite = ImageOps.mirror(sprite)
        if abs(prop.scale - 1.0) > 1e-3:
            nw = max(4, int(round(sprite.width * prop.scale)))
            nh = max(4, int(round(sprite.height * prop.scale)))
            sprite = sprite.resize((nw, nh), Image.Resampling.BILINEAR)

        tlx = int(round(px - sprite.width / 2.0))
        tly = int(round(py - sprite.height / 2.0))
        return sprite, (tlx, tly), (px, py, facing)
