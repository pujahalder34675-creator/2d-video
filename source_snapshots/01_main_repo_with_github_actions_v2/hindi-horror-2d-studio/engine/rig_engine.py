"""Articulated 2D puppet engine modeled directly on Everyday_English action_render.py:
- Affine-bicubic `place()` with zero jitter
- Seamless continuous contoured IK legs (no cutout knee seams) + painted feet & pelvis
- Color-matched shoulder & elbow joint caps (no detached arm seams)
- Soft-feathered skin-cover `face(shape, blink)` with exact per-character Rhubarb lip-sync & natural blinking
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from .schema import CharacterPlacement


def ease(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def mix(a, b, u: float) -> np.ndarray:
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    return a_arr + (b_arr - a_arr) * u


def rot(p, deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    x, y = float(p[0]), float(p[1])
    return np.array([c * x - s * y, s * x + c * y], dtype=float)


def vec_angle(p) -> float:
    return math.degrees(math.atan2(float(p[1]), float(p[0]))) - 90.0


def solve_ik_2d(a, b, l1: float, l2: float, bend: int = -1) -> Tuple[np.ndarray, np.ndarray]:
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    v = b_arr - a_arr
    dist = max(0.01, min(l1 + l2 - 0.1, float(np.linalg.norm(v))))
    cos_val = np.clip((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0)
    th = math.atan2(v[1], v[0]) + bend * math.acos(float(cos_val))
    el = a_arr + np.array([math.cos(th), math.sin(th)], dtype=float) * l1
    vv = b_arr - el
    norm = float(np.linalg.norm(vv))
    if norm > l2:
        b_arr = el + vv / norm * l2
    return el, b_arr


def place(im: Image.Image, pic: Image.Image, pivot, target, deg: float = 0.0, scale: float = 1.0) -> None:
    """Exact affine-bicubic sprite placement around (pivot -> target) from action_render.py."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    tgt = np.asarray(target, dtype=float)
    piv = np.asarray(pivot, dtype=float)
    corners = np.array([[0, 0], [pic.width, 0], [0, pic.height], [pic.width, pic.height]], dtype=float)
    R = np.array([[c, -s], [s, c]], dtype=float)
    out = (corners - piv) @ R.T * scale + tgt
    lo = np.floor(out.min(0)).astype(int) - 2
    hi = np.ceil(out.max(0)).astype(int) + 2
    w_box, h_box = int(hi[0] - lo[0]), int(hi[1] - lo[1])
    if w_box <= 0 or h_box <= 0:
        return
    dx, dy = lo - tgt
    coeff = (
        c / scale,
        s / scale,
        piv[0] + (c * dx + s * dy) / scale,
        -s / scale,
        c / scale,
        piv[1] + (-s * dx + c * dy) / scale,
    )
    p = pic.transform((w_box, h_box), Image.Transform.AFFINE, coeff, Image.Resampling.BICUBIC)
    im.alpha_composite(p, (int(lo[0]), int(lo[1])))


def _shade_rgb(rgb: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return (
        max(0, min(255, int(rgb[0] * factor))),
        max(0, min(255, int(rgb[1] * factor))),
        max(0, min(255, int(rgb[2] * factor))),
    )


class CharacterRig:
    """Loaded painted 2D cutout rig rendered with seamless action_render.py geometry."""

    def __init__(self, char_dir: Path) -> None:
        self.char_dir = char_dir
        self.char_id = char_dir.name
        with (char_dir / "rig.json").open("r", encoding="utf-8") as f:
            self.spec = json.load(f)

        self.parts: Dict[str, Image.Image] = {}
        for name in ("head", "torso", "pelvis", "foot", "upper_arm_near", "forearm_near"):
            p = char_dir / f"{name}.png"
            if p.exists():
                self.parts[name] = Image.open(p).convert("RGBA")

        # Map canonical short names
        self.parts["upper_arm"] = self.parts.get("upper_arm_near") or Image.open(char_dir / "upper_arm_near.png").convert("RGBA")
        self.parts["forearm"] = self.parts.get("forearm_near") or Image.open(char_dir / "forearm_near.png").convert("RGBA")

        self.hands: Dict[str, Image.Image] = {}
        for hp in ("open", "point", "grip_phone", "hold_torch", "fist"):
            p = char_dir / "hands" / f"{hp}.png"
            if p.exists():
                self.hands[hp] = Image.open(p).convert("RGBA")
        self.parts["hand"] = self.hands.get("open")

        self.dark: Dict[str, Image.Image] = {
            k: ImageEnhance.Brightness(v).enhance(0.86) for k, v in self.parts.items() if v is not None
        }

        # Palette & exact face coordinates (read from rig.json with safe defaults)
        pal = self.spec.get("palette", {})
        self.skin_rgb = tuple(pal.get("skin", [200, 145, 110]))
        self.shirt_rgb = tuple(pal.get("shirt", [90, 110, 120]))
        self.pants_rgb = tuple(pal.get("pants", [68, 66, 62]))
        self.sleeve_elbow_rgb = tuple(pal.get("elbow", self.skin_rgb))
        self.can_blink = bool(self.spec.get("can_blink", self.char_id != "ghost_seth"))

        fc = self.spec.get("face_coords", {})
        self.eyes_coords = fc.get("eyes", [[102, 102, 14], [148, 100, 10]])
        self.mouth_center = tuple(fc.get("mouth_center", [130, 152]))
        self.mouth_cover = tuple(fc.get("mouth_cover", [112, 144, 150, 162]))
        self.head_pivot = tuple(self.spec.get("pivots", {}).get("head", [94, 208]))

        self._face_cache: Dict[Tuple[str, bool], Image.Image] = {}

    def face(self, shape: str, blink: bool) -> Image.Image:
        """Soft-feathered skin-cover mouth & blink animation directly on painted head (action_render.py style)."""
        key = (shape, blink and self.can_blink)
        if key in self._face_cache:
            return self._face_cache[key]

        h = self.parts["head"].copy()

        def cover(box, fill_rgb):
            mask = Image.new("L", h.size, 0)
            ImageDraw.Draw(mask).ellipse(box, fill=255)
            p = Image.new("RGBA", h.size, (*fill_rgb, 255))
            p.putalpha(mask.filter(ImageFilter.GaussianBlur(1.4)))
            h.alpha_composite(p)

        if blink and self.can_blink:
            for ex, ey, ew in self.eyes_coords:
                cover((ex - ew - 3, ey - 11, ex + ew + 3, ey + 11), self.skin_rgb)
                ImageDraw.Draw(h).arc(
                    (ex - ew, ey - 5, ex + ew, ey + 6),
                    0,
                    180,
                    fill=(*_shade_rgb(self.skin_rgb, 0.35), 240),
                    width=2,
                )

        if shape not in ("A", "X"):
            cover(self.mouth_cover, self.skin_rgb)
            d = ImageDraw.Draw(h)
            mx, my = self.mouth_center
            mw, mh = {
                "B": (12, 3),
                "C": (11, 7),
                "D": (11, 10),
                "E": (7, 8),
                "F": (6, 8),
                "G": (11, 4),
                "H": (10, 6),
            }.get(shape, (10, 6))
            lip_outline = _shade_rgb(self.skin_rgb, 0.55)
            d.ellipse((mx - mw, my - mh / 2, mx + mw, my + mh / 2 + 1), fill=(108, 42, 42, 245), outline=(*lip_outline, 230), width=1)
            if shape in ("B", "C", "D", "G", "H"):
                d.line((mx - mw + 2, my - mh / 4, mx + mw - 2, my - mh / 4), fill=(246, 240, 228, 245), width=2)

        self._face_cache[key] = h
        return h

    def geom(self, c: Dict) -> Tuple[np.ndarray, object, np.ndarray, float, np.ndarray]:
        root = np.array([c["x"], c["y"]], dtype=float)
        s = float(c["s"])
        lean = float(c.get("lean", 0.0))

        def p(v):
            return root + rot(np.array(v, dtype=float) * s, lean)

        neck = p((10, -198))
        ha = lean + float(c.get("nod", 0.0))
        mouth = neck + rot(np.array([42, -58], dtype=float) * s, ha)
        return root, p, neck, ha, mouth

    def draw_puppet(
        self,
        im: Image.Image,
        t: float,
        c: Dict,
        viseme: str = "X",
        is_speaking: bool = False,
        targets: Optional[Dict[str, Tuple[float, float]]] = None,
        hand_pose: str = "open",
    ) -> Dict[str, np.ndarray]:
        """Draw articulated puppet directly onto `im` (1920x1080 RGBA) with seamless joints & continuous legs."""
        W, H = im.size
        if c.get("flip"):
            cc = dict(c)
            cc["flip"] = False
            layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            tt = {k: (2.0 * c["x"] - v[0], v[1]) for k, v in (targets or {}).items() if v is not None}
            r = self.draw_puppet(layer, t, cc, viseme=viseme, is_speaking=is_speaking, targets=tt, hand_pose=hand_pose)
            im.alpha_composite(ImageOps.mirror(layer), (int(round(2.0 * c["x"] - W)), 0))
            return r

        root, p, neck, ha, mouth = self.geom(c)
        s = float(c["s"])
        ground_y = float(c.get("ground_y", 975.0))
        targets = targets or {}

        # Grounded soft elliptical shadow
        sw = int(175 * s)
        ImageDraw.Draw(im).ellipse(
            (root[0] - sw / 2, ground_y - 12, root[0] + sw / 2, ground_y + 12),
            fill=(10, 12, 20, 95),
        )

        # 1. Continuous contoured IK legs (ZERO knee cutout seams — exact action_render.py algorithm!)
        pants_near = self.pants_rgb
        pants_far = _shade_rgb(self.pants_rgb, 0.82)
        pants_shade_near = _shade_rgb(self.pants_rgb, 0.86)
        pants_shade_far = _shade_rgb(self.pants_rgb, 0.72)
        pants_outline = _shade_rgb(self.pants_rgb, 0.45)

        for side in ("far", "near"):
            off = -30 if side == "far" else 30
            hip = root + np.array([off, 52], dtype=float) * s
            ps = self.dark if side == "far" else self.parts
            if c.get("walk", False):
                q = (float(c.get("phase", t * 1.4)) + (0.0 if side == "near" else 0.5)) % 1.0
                stride = float(c.get("stride", 105.0)) * s
                if q < 0.62:
                    dx = stride * (0.5 - q / 0.62)
                    lift = 0.0
                else:
                    u = (q - 0.62) / 0.38
                    dx = stride * (-0.5 + ease(u))
                    lift = 48.0 * s * math.sin(math.pi * u)
                ankle = np.array([root[0] + off * s + dx, ground_y - 34 * s - lift], dtype=float)
            else:
                ankle = np.array([root[0] + off * s + (12 if side == "near" else -10) * s, ground_y - 34 * s], dtype=float)

            knee, ankle = solve_ik_2d(hip, ankle, 182 * s, 178 * s, -1)
            aa = vec_angle(knee - hip)
            bb = vec_angle(ankle - knee)

            v1 = knee - hip
            v2 = ankle - knee
            n1 = np.array([-v1[1], v1[0]]) / max(1.0, float(np.linalg.norm(v1)))
            n2 = np.array([-v2[1], v2[0]]) / max(1.0, float(np.linalg.norm(v2)))
            nm = n1 + n2
            nm /= max(0.1, float(np.linalg.norm(nm)))

            poly = [
                hip + n1 * 38 * s,
                knee + nm * 32 * s,
                ankle + n2 * 26 * s,
                ankle - n2 * 26 * s,
                knee - nm * 32 * s,
                hip - n1 * 38 * s,
            ]
            d = ImageDraw.Draw(im)
            pts = [tuple(q) for q in poly]
            d.polygon(pts, fill=pants_far if side == "far" else pants_near)
            shade = [
                hip - n1 * 18 * s,
                knee - nm * 16 * s,
                ankle - n2 * 11 * s,
                ankle - n2 * 25 * s,
                knee - nm * 31 * s,
                hip - n1 * 37 * s,
            ]
            d.polygon([tuple(q) for q in shade], fill=pants_shade_far if side == "far" else pants_shade_near)
            d.line(pts + [pts[0]], fill=pants_outline, width=max(2, round(2.5 * s)), joint="curve")
            if abs(aa - bb) > 12:
                d.line([tuple(knee + nm * 20 * s), tuple(knee - nm * 12 * s + np.array([0, 4]) * s)], fill=pants_outline, width=2)
            if "foot" in ps:
                place(im, ps["foot"], (34, 34), ankle, min(12.0, max(-12.0, bb * 0.25)), s * 0.92)

        # 2. Pelvis
        if "pelvis" in self.parts:
            place(im, self.parts["pelvis"], (97, 22), root, 0.0, s * 0.96)

        # 3. Continuous contoured cel-shaded IK arms (ZERO detached sleeves, ZERO crooked cuff gaps!)
        is_short_sleeve = self.char_id in ("ram_bharose", "raju")
        ua_len_base = 122.0
        fa_len_base = 114.0

        def draw_arm(side: str) -> np.ndarray:
            ps = self.dark if side == "far" else self.parts
            sh = p((58, -158) if side == "far" else (-44, -158))
            if side in targets and targets[side] is not None:
                wrist = np.array(targets[side], dtype=float)
            else:
                swing = 24.0 * math.sin(float(c.get("phase", t * 1.4)) * math.tau) * (1 if side == "near" else -1) if c.get("walk") else 0.0
                talk_g = (math.sin(t * 5.2) * 10.0) if (is_speaking and side == "near") else 0.0
                idle_bias = -16.0 if side == "far" else -6.0
                wrist = sh + rot((0, (ua_len_base + fa_len_base) * 0.94 * s), float(c.get("arm_" + side, idle_bias + swing + talk_g)) + float(c.get("lean", 0.0)))

            bend = 1  # Human elbow always bends backward (-X), forearm hinges forward (+X)!
            el, wrist = solve_ik_2d(sh, wrist, ua_len_base * s, fa_len_base * s, bend)
            bb = vec_angle(wrist - el)

            v1 = el - sh
            v2 = wrist - el
            n1 = np.array([-v1[1], v1[0]]) / max(1.0, float(np.linalg.norm(v1)))
            n2 = np.array([-v2[1], v2[0]]) / max(1.0, float(np.linalg.norm(v2)))
            nm = n1 + n2
            nm /= max(0.1, float(np.linalg.norm(nm)))

            dim = 0.84 if side == "far" else 1.0
            sh_col = _shade_rgb(self.shirt_rgb, dim)
            sh_shade = _shade_rgb(self.shirt_rgb, dim * 0.78)
            sh_ink = _shade_rgb(self.shirt_rgb, 0.32)
            sk_col = _shade_rgb(self.skin_rgb, dim)
            sk_shade = _shade_rgb(self.skin_rgb, dim * 0.82)
            sk_ink = _shade_rgb(self.skin_rgb, 0.36)

            d = ImageDraw.Draw(im)

            # Place painted hand DEAD-CENTER on the wrist axis (tucked slightly inside cuff before sleeve overlaps!)
            hand_anchor = el + (wrist - el) * 0.96
            hand_img = self.hands.get(hand_pose if side == "near" else "open") or ps.get("hand")
            if hand_img is not None:
                ag = self.spec.get("arm_geom", {})
                hand_piv = tuple(ag.get("hand_piv", [31, 14]))
                place(im, hand_img, hand_piv, hand_anchor, float(c.get("hand_" + side, bb)), s * 0.82)

            if is_short_sleeve:
                # Upper arm sleeve (72% down upper arm) + bare skin forearm
                sl_end = sh + v1 * 0.72
                # Forearm skin (from sl_end -> elbow -> wrist)
                fa_poly = [
                    sl_end + n1 * 18 * s, el + nm * 17 * s, wrist + n2 * 13 * s,
                    wrist - n2 * 13 * s, el - nm * 17 * s, sl_end - n1 * 18 * s,
                ]
                pts_fa = [tuple(q) for q in fa_poly]
                d.polygon(pts_fa, fill=sk_col)
                fa_sh = [sl_end - n1 * 7 * s, el - nm * 7 * s, wrist - n2 * 5 * s, wrist - n2 * 13 * s, el - nm * 17 * s, sl_end - n1 * 18 * s]
                d.polygon([tuple(q) for q in fa_sh], fill=sk_shade)
                d.line([pts_fa[0], pts_fa[1], pts_fa[2]], fill=sk_ink, width=max(2, round(2.2 * s)), joint="curve")
                d.line([pts_fa[3], pts_fa[4], pts_fa[5]], fill=sk_ink, width=max(2, round(2.2 * s)), joint="curve")

                # Short sleeve cap (shoulder -> sl_end)
                sl_poly = [sh + n1 * 24 * s, sl_end + n1 * 21 * s, sl_end - n1 * 21 * s, sh - n1 * 24 * s]
                pts_sl = [tuple(q) for q in sl_poly]
                r_sh = 23 * s
                d.ellipse((sh[0] - r_sh, sh[1] - r_sh, sh[0] + r_sh, sh[1] + r_sh), fill=sh_col, outline=sh_ink, width=max(2, round(2.0 * s)))
                d.polygon(pts_sl, fill=sh_col)
                d.line(pts_sl + [pts_sl[0]], fill=sh_ink, width=max(2, round(2.2 * s)), joint="curve")
            else:
                # Full-sleeve kurta/coat (Ghost Seth & Watchman Raghunath): continuous sleeve right up to wrist cuff!
                arm_poly = [
                    sh + n1 * 24 * s, el + nm * 21 * s, wrist + n2 * 17 * s,
                    wrist - n2 * 17 * s, el - nm * 21 * s, sh - n1 * 24 * s,
                ]
                pts_a = [tuple(q) for q in arm_poly]
                r_sh = 23 * s
                d.ellipse((sh[0] - r_sh, sh[1] - r_sh, sh[0] + r_sh, sh[1] + r_sh), fill=sh_col, outline=sh_ink, width=max(2, round(2.0 * s)))
                d.polygon(pts_a, fill=sh_col)
                arm_sh = [sh - n1 * 10 * s, el - nm * 9 * s, wrist - n2 * 7 * s, wrist - n2 * 17 * s, el - nm * 21 * s, sh - n1 * 24 * s]
                d.polygon([tuple(q) for q in arm_sh], fill=sh_shade)
                d.line(pts_a + [pts_a[0]], fill=sh_ink, width=max(2, round(2.2 * s)), joint="curve")
                # Crisp sleeve cuff rim right around wrist!
                d.line([tuple(wrist + n2 * 17 * s), tuple(wrist - n2 * 17 * s)], fill=sh_ink, width=max(3, round(3.2 * s)))
            return wrist

        far_wrist = draw_arm("far")

        # 4. Torso
        place(im, self.parts["torso"], (105, 212), p((0, -2)), float(c.get("lean", 0.0)), s * 0.98)

        # 4b. Seamless neck bridge ("mundi") connecting collar cleanly into head with zero throat cut-line
        d_nk = ImageDraw.Draw(im)
        nk_base = p((6, -178))
        nk_top = neck + np.array([0.0, -14.0 * s])
        nk_poly = [
            (nk_base[0] - 20 * s, nk_base[1]), (nk_base[0] + 20 * s, nk_base[1]),
            (nk_top[0] + 17 * s, nk_top[1]), (nk_top[0] - 17 * s, nk_top[1]),
        ]
        d_nk.polygon(nk_poly, fill=self.skin_rgb)

        # 5. Head seated naturally into neck with soft-feathered Rhubarb lip-sync & natural blink
        seed_off = (sum(ord(ch) for ch in self.char_id) % 13) * 0.31
        blink = bool(c.get("eyes_closed", False)) or (((t + 1.4 + seed_off) % 3.9) < 0.13)
        active_shape = viseme if is_speaking else "X"
        head_target = neck + np.array([0.0, 12.0 * s])
        place(im, self.face(active_shape, blink), self.head_pivot, head_target, ha, s * 0.96)

        # 6. Near arm (in front of torso)
        near_wrist = draw_arm("near")
        return {"near": near_wrist, "far": far_wrist, "mouth": mouth, "neck": neck}

    def render_pose(
        self,
        placement: CharacterPlacement,
        t_shot: float,
        t_global: float,
        viseme: str = "X",
        is_speaking: bool = False,
        shot_duration: float = 5.0,
    ) -> Tuple[Image.Image, Tuple[int, int]]:
        """Compatibility wrapper returning full-canvas RGBA layer for StageCompositor."""
        layer = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
        progress = max(0.0, min(1.0, t_shot / max(0.01, shot_duration)))
        s = float(self.spec.get("base_scale", 1.0)) * placement.scale * 0.88
        ground_y = placement.y
        root_y = ground_y - 426.0 * s
        # Multi-phase eased motion (Everyday_English action_render.py style choreography!)
        walk_active = placement.walk > 0.0
        if walk_active and abs(placement.walk_dx) > 1.0:
            u_walk = ease(t_shot / max(0.8, min(3.2, shot_duration * 0.45)))
            world_x = placement.x + placement.walk_dx * u_walk
            walk_now = u_walk < 0.995
        else:
            world_x = placement.x + placement.walk_dx * progress
            walk_now = walk_active

        seed_off = (sum(ord(ch) for ch in self.char_id) % 17) * 0.27
        nod = placement.nod + (math.sin(t_global * 4.6 + seed_off) * 2.8 if is_speaking else math.sin(t_global * 1.4 + seed_off) * 1.4)
        lean = placement.lean + math.sin(t_global * 1.2 + seed_off) * 1.3

        c = {
            "x": world_x,
            "y": root_y,
            "s": s,
            "ground_y": ground_y,
            "flip": placement.facing == -1,
            "lean": lean,
            "nod": nod,
            "walk": walk_now,
            "phase": t_shot * max(0.7, placement.walk) * 1.35,
        }

        # Facing-aware choreographed eased hand IK targets (world coords)
        dir_x = float(placement.facing)
        targets: Dict[str, Tuple[float, float]] = {}
        root, p, neck, _, _ = self.geom(c)
        ear_world = neck + np.array([22.0 * dir_x * s, -54.0 * s])
        rest_near = root + np.array([-42.0 * dir_x * s, 45.0 * s])

        if placement.hand_pose == "grip_phone":
            # Smoothly lift phone from counter up to ear over first 1.2s, then subtle talk motion
            u_lift = ease(t_shot / 1.2)
            counter_pos = root + np.array([115.0 * dir_x * s, 20.0 * s])
            wobble = np.array([3.0 * math.sin(t_global * 3.5), 4.0 * math.cos(t_global * 2.8)]) * u_lift
            targets["near"] = tuple(mix(counter_pos, ear_world, u_lift) + wobble)
        elif placement.hand_pose == "hold_torch":
            # Raise flashlight smoothly and sweep gently forward
            u_raise = ease(t_shot / 1.1)
            sweep = np.array([14.0 * math.sin(t_global * 1.6) * dir_x, 18.0 * math.cos(t_global * 1.3)]) * s
            aim_pos = root + np.array([138.0 * dir_x * s, -105.0 * s]) + sweep
            targets["near"] = tuple(mix(rest_near, aim_pos, u_raise))
        elif placement.hand_pose == "point":
            # Raise arm smoothly to point forward in facing direction with natural gesture cadence
            u_pt = ease((t_shot - 0.3) / 1.1)
            gest = np.array([10.0 * math.sin(t_global * 3.2) * dir_x, 14.0 * math.sin(t_global * 2.4)]) * s
            pt_pos = root + np.array([165.0 * dir_x * s, -148.0 * s]) + gest
            targets["near"] = tuple(mix(rest_near, pt_pos, u_pt))

        self.draw_puppet(layer, t_global, c, viseme=viseme, is_speaking=is_speaking, targets=targets, hand_pose=placement.hand_pose)
        return layer, (0, 0)


class RigCache:
    """Per-worker cache of loaded CharacterRig instances."""

    def __init__(self, assets_root: Path) -> None:
        self.assets_root = assets_root
        self._rigs: Dict[str, CharacterRig] = {}

    def get(self, char_id: str) -> CharacterRig:
        if char_id not in self._rigs:
            self._rigs[char_id] = CharacterRig(self.assets_root / "rigs" / char_id)
        return self._rigs[char_id]


def lookup_viseme(mouth_cues: Optional[List[Dict]], t_audio: float) -> str:
    if not mouth_cues or t_audio < 0.0:
        return "X"
    for cue in mouth_cues:
        if cue["start"] <= t_audio < cue["end"]:
            return str(cue["value"])
    return "X"
