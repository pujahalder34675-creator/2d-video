#!/usr/bin/env python3
"""Extract studio-grade painted 2D puppet parts from 3x3 sprite sheets and install painted 16:9 sets."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_ROOT = REPO_ROOT / "assets"

GRID_PARTS = [
    ("head", 0, 0),
    ("torso", 0, 1),
    ("pelvis", 0, 2),
    ("upper_arm", 1, 0),
    ("forearm", 1, 1),
    ("hand", 1, 2),
    ("thigh", 2, 0),
    ("shin", 2, 1),
    ("foot", 2, 2),
]

TARGET_SIZES: Dict[str, Tuple[int, int]] = {
    "head": (196, 232),
    "torso": (210, 240),
    "pelvis": (195, 138),
    "upper_arm": (78, 152),
    "forearm": (66, 140),
    "hand": (62, 84),
    "thigh": (94, 178),
    "shin": (82, 178),
    "foot": (118, 72),
}

# Soft vertical joint-overlap fades (top_px, bottom_px) matching Everyday_English_Project/prepare_action_rig.py
JOINT_FADES = {
    "pelvis": (0, 26),
    "thigh": (12, 20),
    "shin": (18, 0),
    "upper_arm": (0, 16),
    "forearm": (16, 0),
}


def remove_white_bg_floodfill(cell_rgba: np.ndarray, thresh: int = 238) -> np.ndarray:
    """Remove outer pure-white background via border floodfill while preserving white sclera/dhoti inside outlines."""
    rgb = cell_rgba[:, :, :3].astype(np.int16)
    # Candidate background pixels: very bright and low saturation
    is_white = (rgb[:, :, 0] >= thresh) & (rgb[:, :, 1] >= thresh) & (rgb[:, :, 2] >= thresh)

    h, w = is_white.shape
    seeds = np.zeros_like(is_white, dtype=bool)
    seeds[0, :] = is_white[0, :]
    seeds[-1, :] = is_white[-1, :]
    seeds[:, 0] = is_white[:, 0]
    seeds[:, -1] = is_white[:, -1]

    # Connected white region reachable from borders = true exterior background
    bg_mask = ndimage.binary_propagation(seeds, mask=is_white)
    fg_mask = ~bg_mask

    # Keep largest connected foreground component to strip any stray generation specks
    labels, n = ndimage.label(fg_mask)
    if n > 0:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        fg_mask = labels == counts.argmax()

    fg_mask = ndimage.binary_fill_holes(fg_mask)
    # Slight 1px erosion of white halo + soft Gaussian feathering
    alpha_img = Image.fromarray((fg_mask.astype(np.uint8) * 255), mode="L").filter(ImageFilter.GaussianBlur(0.5))
    out = cell_rgba.copy()
    out[:, :, 3] = np.asarray(alpha_img, dtype=np.uint8)
    return out


def resize_contain(img: Image.Image, target_wh: Tuple[int, int]) -> Image.Image:
    """Resize preserving aspect ratio to fit cleanly inside target_wh, centered horizontally and anchored top."""
    tw, th = target_wh
    scale = min(tw / max(1, img.width), th / max(1, img.height))
    nw = max(4, int(round(img.width * scale)))
    nh = max(4, int(round(img.height * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    canvas.alpha_composite(resized, dest=((tw - nw) // 2, (th - nh) // 2))
    return canvas


def apply_joint_fade(img: Image.Image, top_px: int, bot_px: int) -> Image.Image:
    arr = np.array(img, dtype=np.uint8)
    h = arr.shape[0]
    fade = np.ones(h, dtype=np.float32)
    if top_px > 0:
        fade[:top_px] = np.linspace(0.15, 1.0, top_px)
    if bot_px > 0:
        fade[-bot_px:] = np.linspace(1.0, 0.15, bot_px)
    arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * fade[:, None]).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def darken_rgba(img: Image.Image, factor: float = 0.82) -> Image.Image:
    rgb = ImageEnhance.Brightness(img.convert("RGB")).enhance(factor)
    out = rgb.convert("RGBA")
    out.putalpha(img.getchannel("A"))
    return out


def extract_character_sheet(sheet_path: Path, char_id: str, base_scale: float = 1.0) -> None:
    cdir = ASSETS_ROOT / "rigs" / char_id
    for sub in ("eyes", "mouths", "hands"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(sheet_path, cdir / "puppet_sheet.png")
    im = Image.open(sheet_path).convert("RGBA")
    arr = np.array(im, dtype=np.uint8)
    H, W, _ = arr.shape
    cw, ch = W // 3, H // 3

    extracted: Dict[str, Image.Image] = {}
    for name, row, col in GRID_PARTS:
        x1, x2 = col * cw, (col + 1) * cw
        y1, y2 = row * ch, (row + 1) * ch
        cell = arr[y1:y2, x1:x2]
        clean = remove_white_bg_floodfill(cell, thresh=236)
        alpha = clean[:, :, 3]
        ys, xs = np.where(alpha > 32)
        if len(xs) == 0:
            raise RuntimeError(f"Empty part '{name}' in {sheet_path}")
        pad = 3
        bx1, by1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
        bx2, by2 = min(cell.shape[1], int(xs.max()) + pad + 1), min(cell.shape[0], int(ys.max()) + pad + 1)
        part = Image.fromarray(clean, mode="RGBA").crop((bx1, by1, bx2, by2))

        # Special clean trim for raju's forearm if a hand was drawn below the wrist joint
        if char_id == "raju" and name == "forearm" and part.height > part.width * 2.4:
            part = part.crop((0, 0, part.width, int(part.height * 0.62)))

        part = resize_contain(part, TARGET_SIZES[name])
        if name in JOINT_FADES:
            part = apply_joint_fade(part, *JOINT_FADES[name])
        extracted[name] = part

    # Save primary parts + shaded far limbs for depth
    extracted["head"].save(cdir / "head.png")
    extracted["torso"].save(cdir / "torso.png")
    extracted["pelvis"].save(cdir / "pelvis.png")
    extracted["foot"].save(cdir / "foot.png")

    for limb in ("upper_arm", "forearm", "thigh", "shin"):
        extracted[limb].save(cdir / f"{limb}_near.png")
        darken_rgba(extracted[limb], 0.80).save(cdir / f"{limb}_far.png")

    # Save painted hand + pose variants (phone/torch overlay onto painted hand)
    base_hand = extracted["hand"]
    base_hand.save(cdir / "hands" / "open.png")
    base_hand.save(cdir / "hands" / "point.png")
    base_hand.save(cdir / "hands" / "fist.png")

    # Grip phone painted hand
    hp = base_hand.copy()
    d = ImageDraw.Draw(hp)
    d.rounded_rectangle((28, 12, 54, 62), radius=6, fill=(32, 36, 44, 255), outline=(16, 18, 22, 255), width=3)
    d.rectangle((32, 18, 50, 52), fill=(112, 188, 238, 255))
    hp.save(cdir / "hands" / "grip_phone.png")

    # Hold torch painted hand
    ht = base_hand.copy()
    d = ImageDraw.Draw(ht)
    d.rectangle((24, 34, 60, 52), fill=(46, 50, 58, 255), outline=(16, 18, 22, 255), width=3)
    d.polygon([(54, 28), (61, 24), (61, 62), (54, 58)], fill=(246, 232, 152, 255), outline=(16, 18, 22, 255))
    ht.save(cdir / "hands" / "hold_torch.png")

    # Subtle mouth visemes sized for painted faces (only drawn when speaking; X stays transparent so painted mouth shows!)
    INK = (44, 26, 22, 230)
    visemes = {
        "X": None,
        "A": (18, 4),
        "B": (20, 7),
        "C": (22, 11),
        "D": (24, 15),
        "E": (18, 11),
        "F": (12, 9),
        "G": (20, 8),
        "H": (22, 11),
    }
    for v, dims in visemes.items():
        mimg = Image.new("RGBA", (44, 28), (0, 0, 0, 0))
        if dims is not None:
            mw, mh = dims
            md = ImageDraw.Draw(mimg)
            cx, cy = 22, 14
            md.ellipse((cx - mw // 2, cy - mh // 2, cx + mw // 2, cy + mh // 2), fill=(86, 26, 30, 235), outline=INK, width=2)
            if mh >= 11:
                md.ellipse((cx - mw // 3, cy + 1, cx + mw // 3, cy + mh // 2 - 2), fill=(178, 76, 78, 235))
            if v in ("B", "C", "D", "G", "H"):
                md.rectangle((cx - mw // 3, cy - mh // 2 + 2, cx + mw // 3, cy - mh // 2 + 5), fill=(242, 238, 228, 235))
        mimg.save(cdir / "mouths" / f"{v}.png")

    # Subtle eyelids for blink (only blink.png draws soft skin lids; neutral/angry/scared/shocked keep painted eyes!)
    head_arr = np.array(extracted["head"])
    # Sample average skin tone from cheek area of painted head
    cheek = head_arr[110:145, 95:130]
    valid = cheek[cheek[:, :, 3] > 200]
    skin_rgb = tuple(int(x) for x in np.median(valid[:, :3], axis=0)) if len(valid) else (196, 148, 116)
    for expr in ("neutral", "blink", "angry", "scared", "shocked"):
        eimg = Image.new("RGBA", (86, 36), (0, 0, 0, 0))
        if expr == "blink":
            ed = ImageDraw.Draw(eimg)
            ed.ellipse((6, 6, 38, 28), fill=(*skin_rgb, 245))
            ed.ellipse((46, 6, 78, 28), fill=(*skin_rgb, 245))
            ed.arc((8, 12, 36, 26), start=10, end=170, fill=(38, 22, 18, 240), width=3)
            ed.arc((48, 12, 76, 26), start=10, end=170, fill=(38, 22, 18, 240), width=3)
        eimg.save(cdir / "eyes" / f"{expr}.png")

    rig_spec = {
        "char_id": char_id,
        "style": "painted",
        "base_scale": base_scale,
        "joints": {
            "hip_center": [0, -322],
            "hip_far": [-20, -312],
            "hip_near": [16, -312],
            "shoulder_far": [-46, -492],
            "shoulder_near": [44, -492],
            "neck": [2, -520],
        },
        "lengths": {
            "thigh": 150,
            "shin": 152,
            "upper_arm": 124,
            "forearm": 116,
        },
        "pivots": {
            "torso": [105, 222],
            "pelvis": [97, 36],
            "head": [88, 212],
            "upper_arm_far": [39, 18],
            "forearm_far": [33, 16],
            "upper_arm_near": [39, 18],
            "forearm_near": [33, 16],
            "thigh_far": [47, 16],
            "shin_far": [41, 16],
            "thigh_near": [47, 16],
            "shin_near": [41, 16],
            "hand": [31, 12],
            "foot": [34, 18],
        },
        "face_offsets": {
            "eyes": [82, 82],
            "mouth": [108, 142],
        },
    }
    with (cdir / "rig.json").open("w", encoding="utf-8") as f:
        json.dump(rig_spec, f, indent=2)
    print(f"[extract_painted_rigs] Extracted painted rig -> {cdir}")


def install_painted_backgrounds(bg_map: Dict[str, Path]) -> None:
    """Crop-zoom 1.05x to remove corner sparkle & upscale cleanly to 1920x1080 RGBA backdrops."""
    for set_id, src in bg_map.items():
        if not src.exists():
            continue
        sdir = ASSETS_ROOT / "sets" / set_id
        sdir.mkdir(parents=True, exist_ok=True)
        im = Image.open(src).convert("RGBA")
        # Crop slight 5% margin from right & bottom (keeps 16:9 ratio while cleanly removing bottom-right sparkle)
        w, h = im.size
        crop_w = int(round(w * 0.93))
        crop_h = int(round(h * 0.93))
        im = im.crop((0, 0, crop_w, crop_h)).resize((1920, 1080), Image.Resampling.LANCZOS)
        im.save(sdir / "bg.png")

        # For kirana_store_interior, remove flat procedural fg_mask so the gorgeous painted counter integrates cleanly,
        # and build a matching subtle warm wooden counter foreground strip aligned to the painted counter height!
        if set_id == "kirana_store_interior":
            # Extract lower counter region (y >= 720) from the painted bg itself so characters stand BEHIND the painted counter!
            fg = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
            bg_arr = np.array(im)
            fg_arr = np.zeros_like(bg_arr)
            # Counter top in painted kirana interior sits around y=700..1080 across x=480..1580
            fg_arr[700:1080, 480:1620] = bg_arr[700:1080, 480:1620]
            # Soft feather at top edge y=700..712
            fg_arr[700:712, 480:1620, 3] = (np.linspace(0, 255, 12)[:, None]).astype(np.uint8)
            Image.fromarray(fg_arr, mode="RGBA").save(sdir / "fg_mask.png")

        print(f"[extract_painted_rigs] Installed painted 1920x1080 backdrop -> sets/{set_id}/bg.png")


if __name__ == "__main__":
    gen_dir = Path("/working_dir/c_d43f0df80bf06fa4/user_uploaded_files/ttl=63d/tool_generated")
    char_sheets = {
        "ram_bharose": (gen_dir / "watermarked_img_657932672363534475.png", 1.0),
        "raju": (gen_dir / "watermarked_img_12971714361171276080.png", 0.95),
        "raghunath": (gen_dir / "watermarked_img_16485613499361376957.png", 1.02),
        "ghost_seth": (gen_dir / "watermarked_img_5280694389868759691.png", 1.04),
    }
    for cid, (path, sc) in char_sheets.items():
        if path.exists():
            extract_character_sheet(path, cid, base_scale=sc)

    bgs = {
        "kirana_store_interior": gen_dir / "watermarked_img_17490638669413916010.png",
        "forest_road": gen_dir / "watermarked_img_8396891176818500072.png",
        "haveli_veranda": gen_dir / "watermarked_img_18385021189313561093.png",
        "kirana_store_exterior": gen_dir / "watermarked_img_3990415410414176906.png",
    }
    install_painted_backgrounds(bgs)
