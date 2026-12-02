#!/usr/bin/env python3
"""Generate clean cel-shaded 2D layered PNG rigs, 6 night sets (+ fg_mask & mid_foliage), props, and starter SFX."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

INK = (18, 16, 22, 255)


def _shade(rgb: Tuple[int, int, int], factor: float) -> Tuple[int, int, int, int]:
    return (
        max(0, min(255, int(rgb[0] * factor))),
        max(0, min(255, int(rgb[1] * factor))),
        max(0, min(255, int(rgb[2] * factor))),
        255,
    )


def _draw_capsule_limb(
    w: int,
    h: int,
    base_rgb: Tuple[int, int, int],
    cuff_rgb: Tuple[int, int, int] | None = None,
    width_top: int = 36,
    width_bot: int = 28,
) -> Image.Image:
    """Draw a cel-shaded limb pointing straight down (+Y) with bold dark ink outline & 2-tone shading."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = w // 2
    y0, y1 = 14, h - 14
    poly = [
        (cx - width_top // 2, y0),
        (cx + width_top // 2, y0),
        (cx + width_bot // 2, y1),
        (cx - width_bot // 2, y1),
    ]
    # Rounded caps + body
    d.ellipse((cx - width_top // 2, y0 - width_top // 2, cx + width_top // 2, y0 + width_top // 2), fill=_shade(base_rgb, 1.0), outline=INK, width=4)
    d.ellipse((cx - width_bot // 2, y1 - width_bot // 2, cx + width_bot // 2, y1 + width_bot // 2), fill=_shade(base_rgb, 0.9), outline=INK, width=4)
    d.polygon(poly, fill=_shade(base_rgb, 1.0))

    # Cel-shaded shadow strip on left/back edge & highlight on right/front edge
    shadow_poly = [
        (cx - width_top // 2 + 2, y0),
        (cx - width_top // 6, y0),
        (cx - width_bot // 6, y1),
        (cx - width_bot // 2 + 2, y1),
    ]
    d.polygon(shadow_poly, fill=_shade(base_rgb, 0.72))
    hi_poly = [
        (cx + width_top // 5, y0 + 6),
        (cx + width_top // 2 - 4, y0 + 6),
        (cx + width_bot // 2 - 4, y1 - 6),
        (cx + width_bot // 5, y1 - 6),
    ]
    d.polygon(hi_poly, fill=_shade(base_rgb, 1.15))

    if cuff_rgb is not None:
        d.rectangle((cx - width_bot // 2 - 2, y1 - 18, cx + width_bot // 2 + 2, y1 + 4), fill=_shade(cuff_rgb, 1.0), outline=INK, width=3)

    # Outer ink contour lines
    d.line([(cx - width_top // 2, y0), (cx - width_bot // 2, y1)], fill=INK, width=5)
    d.line([(cx + width_top // 2, y0), (cx + width_bot // 2, y1)], fill=INK, width=5)
    return img


def _build_character(assets_root: Path, char_id: str, cfg: Dict) -> None:
    cdir = assets_root / "rigs" / char_id
    for sub in ("eyes", "mouths", "hands"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    skin = cfg["skin"]
    shirt = cfg["shirt"]
    pants = cfg["pants"]
    hair = cfg["hair"]
    accent = cfg.get("accent", shirt)
    bald = cfg.get("bald", False)
    mustache = cfg.get("mustache", False)
    muffler = cfg.get("muffler")
    dhoti = cfg.get("dhoti", False)
    cap = cfg.get("cap")

    # 1. Torso (220x270, hip pivot at bottom-center (110, 238))
    torso = Image.new("RGBA", (220, 270), (0, 0, 0, 0))
    td = ImageDraw.Draw(torso)
    body_poly = [(48, 36), (172, 36), (160, 242), (60, 242)]
    td.polygon(body_poly, fill=_shade(shirt, 1.0), outline=INK)
    # Cel-shading shadow on left half
    td.polygon([(48, 36), (92, 36), (96, 242), (60, 242)], fill=_shade(shirt, 0.74))
    # Highlight on right shoulder/chest
    td.polygon([(132, 42), (166, 42), (156, 175), (132, 175)], fill=_shade(shirt, 1.14))
    # Collar / neck opening
    td.polygon([(86, 36), (110, 72), (134, 36)], fill=_shade(skin, 0.92), outline=INK)
    # Kurta / shirt placket & buttons
    td.line([(110, 72), (110, 185)], fill=INK, width=3)
    for by in (96, 124, 152):
        td.ellipse((106, by, 114, by + 8), fill=_shade(accent, 0.55), outline=INK, width=2)
    # Belt or dhoti waist wrap
    if dhoti:
        td.rectangle((56, 212, 164, 248), fill=_shade(pants, 1.0), outline=INK, width=4)
        td.line([(62, 226), (158, 226)], fill=_shade(pants, 0.7), width=3)
    else:
        td.rectangle((58, 224, 162, 244), fill=(35, 28, 24, 255), outline=INK, width=3)
        td.rectangle((100, 226, 120, 242), fill=(196, 164, 78, 255), outline=INK, width=2)
    # Optional muffler around neck/shoulders
    if muffler:
        td.rounded_rectangle((66, 24, 154, 62), radius=14, fill=_shade(muffler, 1.0), outline=INK, width=4)
        td.polygon([(124, 54), (154, 54), (160, 148), (130, 142)], fill=_shade(muffler, 0.85), outline=INK)
        td.line([(134, 138), (156, 142)], fill=_shade(muffler, 0.6), width=4)
    # Bold outer contour
    td.line(body_poly + [body_poly[0]], fill=INK, width=5)
    torso.save(cdir / "torso.png")

    # 2. Head (190x210, neck pivot at (95, 188))
    head = Image.new("RGBA", (190, 210), (0, 0, 0, 0))
    hd = ImageDraw.Draw(head)
    # Neck cylinder
    hd.rectangle((77, 156, 113, 198), fill=_shade(skin, 0.84), outline=INK, width=4)
    # Ear (back/left)
    hd.ellipse((32, 96, 56, 132), fill=_shade(skin, 0.88), outline=INK, width=4)
    # Main head oval
    hd.ellipse((42, 34, 154, 172), fill=_shade(skin, 1.0), outline=INK, width=5)
    # Cel-shaded jaw/cheek shadow
    hd.arc((46, 38, 150, 168), start=110, end=235, fill=_shade(skin, 0.78), width=14)
    # Nose
    hd.line([(114, 96), (126, 116), (110, 120)], fill=INK, width=4)
    # Hair or bald sheen
    if bald:
        hd.arc((64, 44, 132, 82), start=205, end=315, fill=_shade(skin, 1.22), width=6)
        # Side fringe hair for Ghost Seth
        hd.pieslice((38, 72, 66, 118), start=90, end=270, fill=_shade(hair, 1.0), outline=INK, width=3)
    else:
        hd.pieslice((36, 22, 158, 116), start=180, end=360, fill=_shade(hair, 1.0), outline=INK, width=4)
        hd.polygon([(40, 68), (58, 66), (54, 108), (38, 96)], fill=_shade(hair, 0.85), outline=INK)
        hd.arc((54, 30, 140, 74), start=200, end=325, fill=_shade(hair, 1.35), width=5)
    if cap:
        hd.rounded_rectangle((36, 20, 158, 62), radius=14, fill=_shade(cap, 1.0), outline=INK, width=4)
        hd.polygon([(130, 48), (178, 56), (170, 68), (118, 62)], fill=_shade(cap, 0.75), outline=INK)
    if mustache:
        # Prominent Indian handlebar/traditional mustache
        hd.polygon([(84, 130), (110, 122), (138, 130), (144, 140), (122, 136), (110, 132), (98, 136), (78, 140)], fill=_shade(hair, 0.9), outline=INK)
    head.save(cdir / "head.png")

    # 3. Limbs
    _draw_capsule_limb(72, 146, _shade(shirt, 0.84)[:3], width_top=36, width_bot=28).save(cdir / "upper_arm_far.png")
    _draw_capsule_limb(68, 138, _shade(skin, 0.88)[:3], width_top=26, width_bot=20).save(cdir / "forearm_far.png")
    _draw_capsule_limb(72, 146, shirt, width_top=38, width_bot=30).save(cdir / "upper_arm_near.png")
    _draw_capsule_limb(68, 138, skin, width_top=28, width_bot=22).save(cdir / "forearm_near.png")

    _draw_capsule_limb(86, 176, _shade(pants, 0.82)[:3], width_top=46, width_bot=36).save(cdir / "thigh_far.png")
    _draw_capsule_limb(82, 176, _shade(pants, 0.78)[:3], cuff_rgb=(36, 26, 22), width_top=34, width_bot=26).save(cdir / "shin_far.png")
    _draw_capsule_limb(86, 176, pants, width_top=48, width_bot=38).save(cdir / "thigh_near.png")
    _draw_capsule_limb(82, 176, _shade(pants, 0.94)[:3], cuff_rgb=(42, 30, 24), width_top=36, width_bot=28).save(cdir / "shin_near.png")

    # 4. Eyes (84x42 placed at face_offsets["eyes"])
    is_ghost = char_id == "ghost_seth"
    for expr in ("neutral", "blink", "angry", "scared", "shocked"):
        eimg = Image.new("RGBA", (84, 42), (0, 0, 0, 0))
        ed = ImageDraw.Draw(eimg)
        if expr == "blink":
            ed.line([(8, 22), (32, 22)], fill=INK, width=5)
            ed.line([(48, 22), (74, 22)], fill=INK, width=5)
        else:
            sclera = (212, 224, 218, 255) if is_ghost else (248, 246, 240, 255)
            iris = (180, 225, 235, 255) if is_ghost else (28, 22, 20, 255)
            if is_ghost:
                # Dark sunken eye sockets
                ed.ellipse((4, 8, 36, 38), fill=(48, 38, 62, 170))
                ed.ellipse((44, 8, 78, 38), fill=(48, 38, 62, 170))
            eye_h = 24 if expr in ("scared", "shocked") else 18
            pupil_r = 3 if expr in ("scared", "shocked") else 6
            for ex in (10, 50):
                ed.ellipse((ex, 22 - eye_h // 2, ex + 24, 22 + eye_h // 2), fill=sclera, outline=INK, width=3)
                ed.ellipse((ex + 13 - pupil_r, 22 - pupil_r, ex + 13 + pupil_r, 22 + pupil_r), fill=iris)
                ed.ellipse((ex + 15, 19, ex + 18, 22), fill=(255, 255, 255, 230))
            # Eyebrows
            if expr == "angry":
                ed.line([(6, 6), (34, 14)], fill=INK, width=5)
                ed.line([(46, 14), (76, 6)], fill=INK, width=5)
            elif expr in ("scared", "shocked"):
                ed.arc((6, 2, 34, 18), start=190, end=350, fill=INK, width=4)
                ed.arc((46, 2, 76, 18), start=190, end=350, fill=INK, width=4)
            else:
                ed.line([(8, 10), (34, 9)], fill=INK, width=4)
                ed.line([(48, 9), (74, 10)], fill=INK, width=4)
        eimg.save(cdir / "eyes" / f"{expr}.png")

    # 5. Mouths (Rhubarb standard A, B, C, D, E, F, G, H, X — 64x38)
    viseme_shapes = {
        "X": ("line", 0, 0),
        "A": ("line", 2, 0),
        "B": ("rect", 24, 8),
        "C": ("oval", 26, 14),
        "D": ("oval", 32, 22),
        "E": ("oval", 22, 16),
        "F": ("oval", 14, 12),
        "G": ("teeth", 24, 10),
        "H": ("oval", 28, 14),
    }
    for v, (kind, mw, mh) in viseme_shapes.items():
        mimg = Image.new("RGBA", (64, 38), (0, 0, 0, 0))
        md = ImageDraw.Draw(mimg)
        cx, cy = 32, 18
        if kind == "line":
            md.line([(18, cy), (46, cy + (1 if v == "A" else 0))], fill=INK, width=4)
        elif kind == "rect":
            md.rounded_rectangle((cx - mw // 2, cy - mh // 2, cx + mw // 2, cy + mh // 2), radius=4, fill=(92, 22, 28, 255), outline=INK, width=3)
            md.rectangle((cx - mw // 2 + 4, cy - mh // 2 + 2, cx + mw // 2 - 4, cy), fill=(242, 240, 232, 255))
        elif kind == "teeth":
            md.rounded_rectangle((cx - mw // 2, cy - mh // 2, cx + mw // 2, cy + mh // 2), radius=4, fill=(242, 240, 232, 255), outline=INK, width=3)
            md.line([(cx - mw // 2 + 2, cy + 2), (cx + mw // 2 - 2, cy + 2)], fill=(135, 32, 38, 255), width=3)
        else:
            md.ellipse((cx - mw // 2, cy - mh // 2, cx + mw // 2, cy + mh // 2), fill=(78, 18, 24, 255), outline=INK, width=3)
            if mh >= 14:
                md.ellipse((cx - mw // 3, cy + 1, cx + mw // 3, cy + mh // 2 - 2), fill=(182, 72, 78, 255))
            if v in ("C", "D", "H"):
                md.rectangle((cx - mw // 3, cy - mh // 2 + 3, cx + mw // 3, cy - mh // 2 + 7), fill=(245, 242, 235, 255))
        mimg.save(cdir / "mouths" / f"{v}.png")

    # 6. Hands (64x64, wrist pivot at (32, 12))
    for hp in ("open", "point", "grip_phone", "hold_torch", "fist"):
        himg = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        hd = ImageDraw.Draw(himg)
        hd.ellipse((18, 10, 46, 38), fill=_shade(skin, 1.0), outline=INK, width=3)
        if hp == "open":
            for fx in (20, 28, 36, 42):
                hd.line([(fx, 34), (fx, 52)], fill=INK, width=5)
                hd.line([(fx, 34), (fx, 50)], fill=_shade(skin, 0.95), width=3)
        elif hp == "point":
            hd.line([(36, 26), (56, 22)], fill=INK, width=7)
            hd.line([(36, 26), (54, 22)], fill=_shade(skin, 1.0), width=4)
        elif hp == "grip_phone":
            hd.rounded_rectangle((28, 4, 52, 48), radius=5, fill=(32, 36, 44, 255), outline=INK, width=3)
            hd.rectangle((32, 10, 48, 40), fill=(85, 165, 225, 255))
            hd.ellipse((18, 18, 40, 38), fill=_shade(skin, 1.0), outline=INK, width=3)
        elif hp == "hold_torch":
            hd.rectangle((26, 20, 58, 36), fill=(48, 52, 60, 255), outline=INK, width=3)
            hd.polygon([(56, 16), (62, 14), (62, 42), (56, 40)], fill=(230, 220, 140, 255), outline=INK)
            hd.ellipse((20, 16, 42, 38), fill=_shade(skin, 1.0), outline=INK, width=3)
        elif hp == "fist":
            hd.rounded_rectangle((18, 14, 46, 40), radius=8, fill=_shade(skin, 0.95), outline=INK, width=4)
        himg.save(cdir / "hands" / f"{hp}.png")

    # 7. rig.json
    rig_spec = {
        "char_id": char_id,
        "base_scale": cfg.get("base_scale", 1.0),
        "joints": {
            "hip_center": [0, -305],
            "hip_far": [-20, -305],
            "hip_near": [18, -305],
            "shoulder_far": [-44, -502],
            "shoulder_near": [44, -502],
            "neck": [2, -522],
        },
        "lengths": {
            "thigh": 146,
            "shin": 148,
            "upper_arm": 116,
            "forearm": 110,
        },
        "pivots": {
            "torso": [110, 238],
            "head": [95, 184],
            "upper_arm_far": [36, 14],
            "forearm_far": [34, 14],
            "upper_arm_near": [36, 14],
            "forearm_near": [34, 14],
            "thigh_far": [43, 14],
            "shin_far": [41, 14],
            "thigh_near": [43, 14],
            "shin_near": [41, 14],
            "hand": [32, 12],
        },
        "face_offsets": {
            "eyes": [64, 72],
            "mouth": [76, 134],
        },
    }
    with (cdir / "rig.json").open("w", encoding="utf-8") as f:
        json.dump(rig_spec, f, indent=2)


def _draw_gradient_sky(d: ImageDraw.ImageDraw, w: int, h: int, top: Tuple[int, int, int], bot: Tuple[int, int, int]) -> None:
    for y in range(0, h, 4):
        t = y / max(1, h - 1)
        c = (
            int(top[0] + (bot[0] - top[0]) * t),
            int(top[1] + (bot[1] - top[1]) * t),
            int(top[2] + (bot[2] - top[2]) * t),
            255,
        )
        d.rectangle((0, y, w, y + 4), fill=c)


def _build_sets(assets_root: Path) -> None:
    W, H = 1920, 1080

    # --- SET 1: kirana_store_interior ---
    sdir = assets_root / "sets" / "kirana_store_interior"
    sdir.mkdir(parents=True, exist_ok=True)
    bg = Image.new("RGBA", (W, H), (38, 34, 30, 255))
    d = ImageDraw.Draw(bg)
    # Aged cream-ochre wall with plaster patches
    d.rectangle((0, 0, W, 780), fill=(92, 82, 66, 255))
    d.rectangle((0, 780, W, H), fill=(52, 42, 34, 255))
    # Wooden shelf rack along back wall
    d.rectangle((80, 90, 1840, 750), fill=(68, 44, 28, 255), outline=INK, width=6)
    jar_colors = [(195, 72, 48), (218, 168, 56), (72, 148, 96), (178, 96, 142), (76, 128, 178), (206, 124, 52)]
    for row_y in (110, 265, 420, 575):
        d.rectangle((92, row_y + 128, 1828, row_y + 148), fill=(96, 62, 36, 255), outline=INK, width=4)
        for col_idx in range(18):
            jx = 115 + col_idx * 94
            jc = jar_colors[(col_idx + row_y) % len(jar_colors)]
            if col_idx % 4 == 0:
                # Tin can (ghee/oil)
                d.rectangle((jx, row_y + 24, jx + 68, row_y + 128), fill=_shade(jc, 0.9), outline=INK, width=4)
                d.rectangle((jx + 10, row_y + 48, jx + 58, row_y + 92), fill=(235, 220, 180, 255), outline=INK, width=2)
            else:
                # Glass jar with lid
                d.rounded_rectangle((jx + 6, row_y + 34, jx + 62, row_y + 128), radius=10, fill=_shade(jc, 0.95), outline=INK, width=4)
                d.rectangle((jx + 14, row_y + 20, jx + 54, row_y + 36), fill=(44, 34, 30, 255), outline=INK, width=3)
    # Hanging bulb wire + tungsten bulb
    d.line([(960, 0), (960, 155)], fill=INK, width=6)
    d.ellipse((932, 150, 988, 212), fill=(255, 232, 155, 255), outline=INK, width=4)
    # Wall clock showing ~1:30 AM
    d.ellipse((1580, 110, 1710, 240), fill=(232, 224, 200, 255), outline=INK, width=6)
    d.line([(1645, 175), (1668, 150)], fill=INK, width=5)
    d.line([(1645, 175), (1645, 218)], fill=INK, width=4)
    bg.save(sdir / "bg.png")

    # Foreground occlusion mask: Wooden Kirana Shop Counter + ledger + scale
    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    fd.rectangle((0, 745, W, H), fill=(104, 66, 38, 255), outline=INK, width=6)
    fd.rectangle((0, 725, W, 765), fill=(138, 90, 52, 255), outline=INK, width=5)
    for vx in range(180, W, 240):
        fd.line([(vx, 765), (vx, H)], fill=(68, 42, 24, 255), width=5)
    # Red Bahi-Khata ledger book on counter
    fd.polygon([(260, 738), (440, 738), (465, 790), (245, 790)], fill=(156, 32, 34, 255), outline=INK)
    # Brass weighing scale on right
    fd.rectangle((1480, 695, 1640, 732), fill=(176, 138, 56, 255), outline=INK, width=4)
    fd.line([(1560, 620), (1560, 695)], fill=(176, 138, 56, 255), width=8)
    fd.line([(1465, 628), (1655, 628)], fill=INK, width=5)
    fg.save(sdir / "fg_mask.png")

    # --- SET 2: kirana_store_exterior ---
    sdir = assets_root / "sets" / "kirana_store_exterior"
    sdir.mkdir(parents=True, exist_ok=True)
    bg = Image.new("RGBA", (W, H), (14, 20, 36, 255))
    d = ImageDraw.Draw(bg)
    _draw_gradient_sky(d, W, 620, (10, 16, 32), (26, 38, 62))
    # Full hazy moon
    d.ellipse((1520, 90, 1650, 220), fill=(224, 232, 212, 255))
    # Distant village roofline
    d.polygon([(0, 620), (0, 480), (260, 460), (420, 510), (700, 490), (1920, 520), (1920, 620)], fill=(20, 26, 40, 255))
    # Kirana storefront building on left-center
    d.rectangle((120, 240, 1140, 790), fill=(116, 102, 84, 255), outline=INK, width=6)
    # Slanted corrugated tin roof
    d.polygon([(80, 250), (1180, 250), (1140, 180), (130, 180)], fill=(66, 74, 84, 255), outline=INK)
    # Shop signboard
    d.rectangle((260, 268, 980, 355), fill=(158, 36, 34, 255), outline=INK, width=5)
    d.rectangle((276, 282, 964, 341), outline=(238, 198, 72, 255), width=3)
    # Half-open corrugated shutter & warm interior doorway
    d.rectangle((280, 385, 960, 790), fill=(76, 56, 38, 255), outline=INK, width=6)
    d.rectangle((280, 385, 960, 510), fill=(94, 106, 118, 255), outline=INK, width=5)
    for sy in range(405, 505, 18):
        d.line([(285, sy), (955, sy)], fill=(58, 66, 74, 255), width=3)
    # Dirt & tarmac lane
    d.rectangle((0, 790, W, H), fill=(46, 44, 48, 255))
    d.line([(0, 810), (W, 810)], fill=(28, 28, 32, 255), width=5)
    bg.save(sdir / "bg.png")

    mid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid)
    # Roadside neem tree silhouette on right
    md.rectangle((1640, 340, 1710, 810), fill=(26, 22, 20, 255), outline=INK, width=4)
    for cx, cy, r in ((1600, 290, 120), (1720, 260, 130), (1820, 330, 110), (1540, 370, 95)):
        md.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(22, 42, 32, 245), outline=INK, width=4)
    mid.save(sdir / "mid_foliage.png")

    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    fd.rectangle((0, 620, 74, H), fill=(36, 32, 30, 255), outline=INK, width=5)
    fd.arc((-60, 40, 1980, 160), start=0, end=180, fill=(14, 14, 18, 220), width=4)
    fg.save(sdir / "fg_mask.png")

    # --- SET 3: raju_room ---
    sdir = assets_root / "sets" / "raju_room"
    sdir.mkdir(parents=True, exist_ok=True)
    bg = Image.new("RGBA", (W, H), (30, 32, 38, 255))
    d = ImageDraw.Draw(bg)
    d.rectangle((0, 0, W, 790), fill=(72, 76, 74, 255))
    d.rectangle((0, 790, W, H), fill=(48, 44, 40, 255))
    # Small barred window letting in blue moonlight
    d.rectangle((1220, 180, 1520, 460), fill=(28, 46, 78, 255), outline=INK, width=6)
    for bx in (1295, 1370, 1445):
        d.line([(bx, 180), (bx, 460)], fill=INK, width=7)
    # Wooden charpai (cot) with folded quilt
    d.rectangle((220, 730, 920, 810), fill=(116, 76, 44, 255), outline=INK, width=5)
    d.rectangle((240, 680, 890, 742), fill=(148, 72, 62, 255), outline=INK, width=4)
    d.rectangle((250, 810, 286, 940), fill=(86, 54, 30, 255), outline=INK, width=4)
    d.rectangle((860, 810, 896, 940), fill=(86, 54, 30, 255), outline=INK, width=4)
    # Hanging wall lantern
    d.rectangle((640, 280, 700, 370), fill=(242, 196, 98, 255), outline=INK, width=4)
    bg.save(sdir / "bg.png")

    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    fd.rectangle((0, 0, 120, H), fill=(42, 28, 20, 255), outline=INK, width=6)
    fd.rectangle((1800, 0, W, H), fill=(42, 28, 20, 255), outline=INK, width=6)
    fg.save(sdir / "fg_mask.png")

    # --- SET 4: forest_road ---
    sdir = assets_root / "sets" / "forest_road"
    sdir.mkdir(parents=True, exist_ok=True)
    bg = Image.new("RGBA", (W, H), (12, 18, 30, 255))
    d = ImageDraw.Draw(bg)
    _draw_gradient_sky(d, W, 640, (8, 14, 28), (22, 38, 56))
    d.ellipse((920, 80, 1040, 200), fill=(212, 224, 218, 230))
    # Distant misty tree line
    for tx in range(0, W + 80, 90):
        th = 240 + (tx * 37) % 160
        d.polygon([(tx, 660), (tx + 45, 660 - th), (tx + 90, 660)], fill=(18, 30, 34, 255))
    # Ground & winding dark rural road
    d.rectangle((0, 660, W, H), fill=(26, 36, 28, 255))
    d.polygon([(0, 830), (W, 790), (W, 1020), (0, 1055)], fill=(44, 46, 52, 255), outline=INK)
    for dx in range(60, W, 190):
        d.line([(dx, 935), (dx + 90, 928)], fill=(148, 144, 128, 180), width=6)
    bg.save(sdir / "bg.png")

    mid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid)
    for tx in (140, 520, 1340, 1740):
        md.rectangle((tx, 160, tx + 64, 790), fill=(22, 20, 22, 255), outline=INK, width=4)
        for ox, oy, r in ((-55, 190, 110), (45, 140, 125), (105, 220, 95)):
            md.ellipse((tx + ox - r, oy - r, tx + ox + r, oy + r), fill=(18, 36, 28, 240), outline=INK, width=4)
    mid.save(sdir / "mid_foliage.png")

    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    # Dark roadside grass & overhanging branch silhouettes in foreground
    for gx in range(0, W, 65):
        gh = 48 + (gx * 29) % 45
        fd.polygon([(gx, H), (gx + 22, H - gh), (gx + 44, H)], fill=(14, 22, 18, 245))
    fd.polygon([(0, 0), (360, 0), (240, 150), (0, 210)], fill=(12, 20, 18, 235))
    fg.save(sdir / "fg_mask.png")

    # --- SET 5: kalakankar_muhana ---
    sdir = assets_root / "sets" / "kalakankar_muhana"
    sdir.mkdir(parents=True, exist_ok=True)
    bg = Image.new("RGBA", (W, H), (14, 20, 32, 255))
    d = ImageDraw.Draw(bg)
    _draw_gradient_sky(d, W, 660, (10, 15, 28), (28, 38, 54))
    d.ellipse((1420, 110, 1530, 220), fill=(216, 224, 204, 235))
    # Abandoned rural huts in background
    for hx in (180, 520, 1340):
        d.rectangle((hx, 520, hx + 240, 690), fill=(36, 34, 38, 255), outline=INK, width=4)
        d.polygon([(hx - 20, 520), (hx + 120, 440), (hx + 260, 520)], fill=(28, 26, 30, 255), outline=INK)
    d.rectangle((0, 680, W, H), fill=(38, 38, 40, 255))
    # Weathered milestone
    d.rounded_rectangle((1460, 740, 1550, 860), radius=24, fill=(176, 172, 156, 255), outline=INK, width=5)
    d.rectangle((1460, 740, 1550, 785), fill=(198, 158, 42, 255), outline=INK, width=4)
    bg.save(sdir / "bg.png")

    mid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid)
    # Giant ancient peepal tree
    md.rectangle((860, 240, 990, 730), fill=(28, 24, 24, 255), outline=INK, width=5)
    for cx, cy, r in ((760, 240, 150), (930, 180, 180), (1120, 240, 150), (880, 320, 130)):
        md.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(20, 38, 30, 245), outline=INK, width=4)
    mid.save(sdir / "mid_foliage.png")

    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    fd.rectangle((60, 460, 92, H), fill=(42, 36, 32, 255), outline=INK, width=4)
    fd.polygon([(40, 480), (310, 480), (340, 520), (310, 560), (40, 560)], fill=(128, 120, 102, 255), outline=INK)
    fg.save(sdir / "fg_mask.png")

    # --- SET 6: haveli_veranda ---
    sdir = assets_root / "sets" / "haveli_veranda"
    sdir.mkdir(parents=True, exist_ok=True)
    bg = Image.new("RGBA", (W, H), (18, 16, 26, 255))
    d = ImageDraw.Draw(bg)
    _draw_gradient_sky(d, W, 380, (10, 12, 24), (24, 26, 42))
    # Decaying ancestral Haveli facade & veranda arches
    d.rectangle((140, 120, 1780, 820), fill=(86, 76, 68, 255), outline=INK, width=6)
    # Ornate parapet top
    for px in range(160, 1760, 100):
        d.pieslice((px, 75, px + 80, 155), start=180, end=360, fill=(74, 64, 58, 255), outline=INK, width=4)
    # Three deep dark veranda arches
    for ax in (260, 760, 1260):
        d.rectangle((ax, 340, ax + 380, 820), fill=(22, 18, 26, 255), outline=INK, width=6)
        d.pieslice((ax, 220, ax + 380, 460), start=180, end=360, fill=(22, 18, 26, 255), outline=INK, width=6)
    # Heavy weathered wooden central Haveli doors
    d.rectangle((830, 390, 1070, 820), fill=(68, 42, 28, 255), outline=INK, width=6)
    d.line([(950, 390), (950, 820)], fill=INK, width=6)
    # Stone veranda steps & courtyard floor
    d.rectangle((0, 820, W, H), fill=(52, 48, 46, 255))
    d.rectangle((140, 800, 1780, 855), fill=(98, 88, 78, 255), outline=INK, width=5)
    bg.save(sdir / "bg.png")

    mid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid)
    # Overgrown hanging vines
    for vx in (220, 700, 1210, 1710):
        for vy in range(140, 440, 34):
            md.ellipse((vx - 18, vy, vx + 18, vy + 28), fill=(24, 44, 30, 230), outline=INK, width=2)
    mid.save(sdir / "mid_foliage.png")

    # Foreground occlusion mask: Rusty iron Haveli gate bars on left & right edges
    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    # Stone gate pillars on extreme sides
    fd.rectangle((0, 120, 125, H), fill=(62, 54, 50, 255), outline=INK, width=6)
    fd.rectangle((1795, 120, W, H), fill=(62, 54, 50, 255), outline=INK, width=6)
    # Iron bars partially open at edges for framing depth
    for bx in (155, 205, 255, 1665, 1715, 1765):
        fd.rectangle((bx, 180, bx + 14, H), fill=(28, 24, 26, 255), outline=INK, width=3)
        fd.polygon([(bx - 4, 180), (bx + 7, 146), (bx + 18, 180)], fill=(28, 24, 26, 255), outline=INK)
    fd.rectangle((125, 280, 280, 302), fill=(28, 24, 26, 255), outline=INK, width=3)
    fd.rectangle((1640, 280, 1795, 302), fill=(28, 24, 26, 255), outline=INK, width=3)
    fg.save(sdir / "fg_mask.png")


def _build_props(assets_root: Path) -> None:
    pdir = assets_root / "props"
    pdir.mkdir(parents=True, exist_ok=True)

    # 1. White Pickup Truck Body (640x290) with stacked flour sacks in rear bed
    tb = Image.new("RGBA", (640, 290), (0, 0, 0, 0))
    d = ImageDraw.Draw(tb)
    # Stacked flour sacks in rear cargo bed
    for sx, sy in ((54, 96), (146, 98), (98, 56), (195, 70)):
        d.rounded_rectangle((sx, sy, sx + 108, sy + 72), radius=24, fill=(214, 198, 166, 255), outline=INK, width=4)
    # Cargo bed
    d.rectangle((28, 132, 365, 224), fill=(224, 226, 228, 255), outline=INK, width=6)
    d.rectangle((28, 182, 365, 224), fill=(186, 192, 198, 255), outline=INK, width=4)
    # Cab
    d.polygon([(365, 224), (365, 68), (512, 68), (576, 138), (618, 152), (618, 224)], fill=(236, 238, 240, 255), outline=INK)
    d.line([(365, 224), (365, 68), (512, 68), (576, 138), (618, 152), (618, 224), (365, 224)], fill=INK, width=6)
    # Cab window
    d.polygon([(388, 86), (502, 86), (552, 136), (388, 136)], fill=(64, 92, 118, 255), outline=INK)
    # Bumper & Headlight lamp
    d.rectangle((592, 162, 624, 194), fill=(255, 238, 156, 255), outline=INK, width=4)
    d.rectangle((14, 212, 630, 234), fill=(48, 50, 56, 255), outline=INK, width=4)
    # Wheel wells
    for wx in (130, 508):
        d.pieslice((wx - 58, 174, wx + 58, 290), start=180, end=360, fill=(22, 24, 28, 255), outline=INK, width=4)
    tb.save(pdir / "pickup_truck_body.png")

    # Pickup wheel (104x104)
    tw = Image.new("RGBA", (104, 104), (0, 0, 0, 0))
    d = ImageDraw.Draw(tw)
    d.ellipse((6, 6, 98, 98), fill=(32, 34, 38, 255), outline=INK, width=6)
    d.ellipse((24, 24, 80, 80), fill=(172, 176, 182, 255), outline=INK, width=4)
    for ang in range(0, 360, 60):
        rad = math.radians(ang)
        d.line([(52, 52), (52 + 24 * math.cos(rad), 52 + 24 * math.sin(rad))], fill=INK, width=4)
    d.ellipse((44, 44, 60, 60), fill=(68, 72, 78, 255), outline=INK, width=3)
    tw.save(pdir / "pickup_truck_wheel.png")

    # 2. Bicycle Frame (410x240) + Wheel (116x116)
    bf = Image.new("RGBA", (410, 240), (0, 0, 0, 0))
    d = ImageDraw.Draw(bf)
    d.line([(96, 176), (190, 176), (275, 92), (168, 92), (96, 176)], fill=(38, 44, 52, 255), width=8)
    d.line([(190, 176), (162, 68)], fill=(38, 44, 52, 255), width=8)
    d.line([(275, 92), (318, 176)], fill=(38, 44, 52, 255), width=8)
    d.line([(275, 92), (264, 52), (306, 46)], fill=(180, 184, 190, 255), width=7)
    d.rounded_rectangle((132, 54, 192, 74), radius=8, fill=(56, 36, 26, 255), outline=INK, width=4)
    bf.save(pdir / "bicycle_frame.png")

    bw = Image.new("RGBA", (116, 116), (0, 0, 0, 0))
    d = ImageDraw.Draw(bw)
    d.ellipse((6, 6, 110, 110), outline=(28, 30, 34, 255), width=10)
    d.ellipse((14, 14, 102, 102), outline=(176, 180, 186, 255), width=4)
    for ang in range(0, 360, 45):
        rad = math.radians(ang)
        d.line([(58, 58), (58 + 44 * math.cos(rad), 58 + 44 * math.sin(rad))], fill=(180, 184, 190, 200), width=2)
    bw.save(pdir / "bicycle_wheel.png")

    # 3. Red Landline Phone (160x130)
    ph = Image.new("RGBA", (160, 130), (0, 0, 0, 0))
    d = ImageDraw.Draw(ph)
    d.rounded_rectangle((22, 46, 138, 118), radius=14, fill=(176, 28, 32, 255), outline=INK, width=5)
    d.rounded_rectangle((10, 18, 150, 50), radius=16, fill=(198, 36, 40, 255), outline=INK, width=5)
    d.ellipse((58, 62, 102, 106), fill=(235, 228, 212, 255), outline=INK, width=4)
    ph.save(pdir / "red_landline.png")

    # 4. Smartphone (90x150)
    sp = Image.new("RGBA", (90, 150), (0, 0, 0, 0))
    d = ImageDraw.Draw(sp)
    d.rounded_rectangle((14, 10, 76, 140), radius=10, fill=(28, 32, 38, 255), outline=INK, width=5)
    d.rectangle((22, 24, 68, 122), fill=(96, 178, 232, 255), outline=INK, width=2)
    sp.save(pdir / "smartphone.png")

    # 5. Flour Sack (180x210)
    fs = Image.new("RGBA", (180, 210), (0, 0, 0, 0))
    d = ImageDraw.Draw(fs)
    d.rounded_rectangle((24, 46, 156, 196), radius=36, fill=(214, 196, 162, 255), outline=INK, width=5)
    d.polygon([(52, 48), (74, 16), (106, 16), (128, 48)], fill=(198, 178, 142, 255), outline=INK)
    d.line([(48, 52), (132, 52)], fill=(142, 56, 42, 255), width=8)
    d.rectangle((54, 96, 126, 146), fill=(168, 52, 44, 210), outline=INK, width=3)
    fs.save(pdir / "flour_sack.png")

    # 6. Ghee Tin (140x180)
    gt = Image.new("RGBA", (140, 180), (0, 0, 0, 0))
    d = ImageDraw.Draw(gt)
    d.rectangle((20, 28, 120, 168), fill=(216, 168, 48, 255), outline=INK, width=5)
    d.rectangle((56, 10, 84, 28), fill=(176, 46, 38, 255), outline=INK, width=4)
    d.rectangle((32, 64, 108, 124), fill=(242, 232, 196, 255), outline=INK, width=3)
    gt.save(pdir / "ghee_tin.png")

    # 7. Matchbox (110x78)
    mb = Image.new("RGBA", (110, 78), (0, 0, 0, 0))
    d = ImageDraw.Draw(mb)
    d.rectangle((14, 14, 96, 64), fill=(216, 182, 54, 255), outline=INK, width=4)
    d.rectangle((24, 22, 86, 54), fill=(182, 42, 34, 255), outline=INK, width=3)
    mb.save(pdir / "matchbox.png")

    # 8. Fake Notes Bundle (Children's Bank of India style play currency bundle — 340x200)
    fn = Image.new("RGBA", (340, 200), (0, 0, 0, 0))
    d = ImageDraw.Draw(fn)
    for off in (18, 12, 6, 0):
        d.rounded_rectangle((28 + off, 32 + off, 296 + off, 152 + off), radius=8, fill=(198, 152, 178, 255), outline=INK, width=4)
    d.rectangle((132, 30, 196, 154), fill=(238, 224, 176, 255), outline=INK, width=4)
    d.ellipse((54, 62, 114, 122), fill=(228, 206, 218, 255), outline=INK, width=3)
    d.rectangle((212, 56, 276, 126), fill=(166, 114, 148, 255), outline=INK, width=3)
    fn.save(pdir / "fake_notes_bundle.png")

    # 9. Red Envelope (240x160)
    re_img = Image.new("RGBA", (240, 160), (0, 0, 0, 0))
    d = ImageDraw.Draw(re_img)
    d.rounded_rectangle((18, 22, 222, 142), radius=8, fill=(162, 24, 28, 255), outline=INK, width=5)
    d.polygon([(18, 22), (120, 88), (222, 22)], fill=(134, 18, 22, 255), outline=INK)
    d.ellipse((104, 72, 136, 104), fill=(226, 184, 58, 255), outline=INK, width=3)
    re_img.save(pdir / "red_envelope.png")


def generate_all(assets_root: Path) -> None:
    characters = {
        "ram_bharose": {
            "skin": (212, 162, 126),
            "shirt": (32, 136, 142),  # Teal t-shirt
            "pants": (48, 54, 66),
            "hair": (26, 22, 24),
            "accent": (22, 92, 98),
            "mustache": True,
            "base_scale": 1.0,
        },
        "raju": {
            "skin": (198, 148, 112),
            "shirt": (126, 106, 82),  # Muted earthy shirt
            "pants": (58, 52, 46),
            "hair": (24, 20, 20),
            "accent": (92, 76, 58),
            "mustache": False,
            "base_scale": 0.94,
        },
        "raghunath": {
            "skin": (192, 144, 110),
            "shirt": (146, 132, 92),  # Khaki watchman coat
            "pants": (92, 84, 62),
            "hair": (118, 118, 122),
            "accent": (112, 98, 66),
            "mustache": True,
            "muffler": (122, 46, 42),
            "cap": (116, 104, 72),
            "base_scale": 1.02,
        },
        "ghost_seth": {
            "skin": (182, 188, 184),  # Pale eerie spectral tone
            "shirt": (98, 52, 124),   # Purple kurta
            "pants": (222, 216, 198), # Dhoti
            "hair": (124, 124, 128),
            "accent": (72, 34, 92),
            "bald": True,
            "mustache": True,
            "muffler": (108, 72, 48), # Brown muffler
            "dhoti": True,
            "base_scale": 1.04,
        },
    }

    for cid, cfg in characters.items():
        _build_character(assets_root, cid, cfg)

    _build_sets(assets_root)
    _build_props(assets_root)

    # Generate starter SFX WAVs if audio_pipeline.sfx_synth is available
    try:
        from audio_pipeline.sfx_synth import ensure_starter_sfx
        ensure_starter_sfx(assets_root / "sfx")
    except Exception as exc:
        print(f"[starter_assets] Note: deferred SFX generation ({exc})")

    print(f"[starter_assets] Generated 4 rigs, 6 sets (+ fg_mask), 9 props/vehicles in {assets_root}")


if __name__ == "__main__":
    root = REPO_ROOT / "assets"
    generate_all(root)
