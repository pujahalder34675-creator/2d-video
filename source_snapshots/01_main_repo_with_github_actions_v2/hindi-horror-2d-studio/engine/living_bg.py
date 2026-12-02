"""
Open-Source CPU Living-Background & Smooth Mesh-Warp Motion Engine
Uses NumPy + SciPy map_coordinates + Pillow to animate static 2D painted backgrounds
and character walking strides with zero hard pixel seams.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import map_coordinates

def smooth_walk_warp(sp_rgba, t_global, phase=0.0, freq=3.4):
    """
    Continuous, tear-free 2D mesh-warp walking gait for a back/side walking sprite.
    Slow, dignified pace ('dheere dheere') with alternating leg swing, subtle hip sway,
    and gentle lantern/stick oscillation.
    """
    arr = np.array(sp_rgba, dtype=np.float32)
    H, W = arr.shape[:2]
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    ny = ys / max(1.0, H - 1)
    nx = xs / max(1.0, W - 1)

    s = math.sin(t_global * freq + phase)
    c = math.cos(t_global * freq + phase)

    # Smooth hip weight (0 above waist, ramps smoothly 0->1 across legs y=0.52..0.95)
    leg_w = np.clip((ny - 0.52) / 0.35, 0.0, 1.0) ** 1.5
    # Smooth left vs right leg weights (no hard seam!)
    left_w = 1.0 / (1.0 + np.exp((nx - 0.44) * 14.0))
    right_w = 1.0 / (1.0 + np.exp(-(nx - 0.46) * 14.0))

    # Alternating gentle vertical step lift + subtle forward-back stride swing
    dy_legs = -(max(0.0, s) * 14.0 * left_w + max(0.0, -s) * 14.0 * right_w) * leg_w
    dx_legs = (s * 7.5 * left_w - s * 7.5 * right_w) * leg_w

    # Gentle upper-body sway & lantern pendulum on far-left (nx < 0.32, ny in 0.42..0.75)
    torso_w = np.clip(1.0 - (ny / 0.65), 0.0, 1.0)
    dx_torso = s * 3.5 * torso_w
    dy_torso = -abs(c) * 3.0 * torso_w

    src_y = np.clip(ys - dy_legs - dy_torso, 0, H - 1)
    src_x = np.clip(xs - dx_legs - dx_torso, 0, W - 1)

    out = np.empty_like(arr)
    for ch in range(4):
        out[:, :, ch] = map_coordinates(arr[:, :, ch], [src_y, src_x], order=1, mode="constant", cval=0.0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")

def animate_dholak_courtyard(bg_1280_rgb, t_global):
    """
    Brings wedding_women_dholak.png to life with smooth localized mesh-warp motion:
    - Dholak player's hands beating the drum rhythmically
    - All 4 foreground women rolling laddoos & nodding gently on independent phases
    - Hanging marigold garlands swaying in the night breeze
    - Hanging oil lantern pendulum swing + warm flickering radial light + orbiting fireflies
    """
    arr = np.array(bg_1280_rgb, dtype=np.float32)
    H, W = arr.shape[:2]
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    dx = np.zeros((H, W), dtype=np.float32)
    dy = np.zeros((H, W), dtype=np.float32)

    def add_blob(cx_1920, cy_1920, rx_1920, ry_1920, ddx, ddy):
        cx, cy = cx_1920 * (W / 1920.0), cy_1920 * (H / 1080.0)
        rx, ry = rx_1920 * (W / 1920.0), ry_1920 * (H / 1080.0)
        r2 = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
        w = np.exp(-r2 * 1.8)
        dx[:] += ddx * w
        dy[:] += ddy * w

    # 1. Dholak drumming hands + drum bounce (energetic 4.2 Hz beat)
    beat = math.sin(t_global * 26.0)
    add_blob(735, 650, 95, 75, beat * 5.5, abs(beat) * 9.5)
    add_blob(695, 560, 70, 70, math.sin(t_global * 6.5) * 2.0, math.sin(t_global * 13.0) * 2.5)
    # 2nd veranda woman clapping/singing
    add_blob(865, 585, 75, 85, math.sin(t_global * 6.5 + 1.0) * 2.2, math.cos(t_global * 13.0) * 2.5)

    # 2. Four foreground women rolling laddoos (hands + gentle head/torso breathing on separate phases)
    women = [
        (960, 955, 855, 800, 0.0, 5.2),
        (1055, 860, 1005, 710, 1.4, 4.7),
        (1360, 855, 1385, 695, 2.7, 5.0),
        (1575, 920, 1680, 735, 4.1, 4.5),
    ]
    for hx, hy, bx, by, ph, freq in women:
        add_blob(hx, hy, 85, 65, math.sin(t_global * freq + ph) * 8.5, math.cos(t_global * freq + ph) * 6.5)
        add_blob(bx, by, 105, 115, math.sin(t_global * 2.1 + ph) * 2.0, math.sin(t_global * 2.8 + ph) * 2.4)

    # 3. Hanging marigold garlands swaying in breeze (top-left/center)
    add_blob(450, 180, 320, 140, math.sin(t_global * 2.6) * 9.0, math.cos(t_global * 2.4) * 1.5)
    add_blob(960, 220, 260, 150, math.sin(t_global * 2.8 + 0.8) * 9.5, math.cos(t_global * 2.6) * 1.5)

    # 4. Hanging oil lantern pendulum swing + night trees on right
    add_blob(1352, 240, 110, 130, math.sin(t_global * 2.4) * 11.0, 0.0)
    add_blob(1620, 380, 300, 220, math.sin(t_global * 2.0 + 0.5) * 5.0, 0.0)

    src_x = np.clip(xs - dx, 0, W - 1)
    src_y = np.clip(ys - dy, 0, H - 1)
    out = np.empty_like(arr)
    for ch in range(3):
        out[:, :, ch] = map_coordinates(arr[:, :, ch], [src_y, src_x], order=1, mode="nearest")
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

    # Warm flickering oil-lantern glow + drifting fireflies
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    lx = int(1352 * (W / 1920.0) + math.sin(t_global * 2.2) * 4.0)
    ly = int(240 * (H / 1080.0))
    flicker = 0.86 + 0.14 * math.sin(t_global * 17.0) + 0.08 * math.sin(t_global * 29.0)
    r_g = int(165 * flicker)
    gd.ellipse([lx - r_g, ly - r_g, lx + r_g, ly + r_g], fill=(255, 185, 55, int(48 * flicker)))
    # Orbiting warm night moths / fireflies
    for k in range(6):
        fx = lx + int(math.sin(t_global * (1.8 + k * 0.4) + k * 1.7) * (65 + k * 28))
        fy = ly + int(math.cos(t_global * (2.3 + k * 0.3) + k * 2.1) * (45 + k * 18))
        gd.ellipse([fx - 3, fy - 3, fx + 3, fy + 3], fill=(255, 240, 150, 195))
    im.alpha_composite(glow.filter(ImageFilter.GaussianBlur(radius=14)))
    return im

def render_hut_door_entry(bg_1920_rgb, walker_sp_rgba, u, t_global):
    """
    Animates Chaukidar Kaka walking up the stone steps into the OPEN hut doorway
    and then smoothly swinging the wooden door SHUT behind him!
    Door box in 1920x1080 hut_door_closed_night.png: x=1300..1515, y=408..890.
    """
    bg = bg_1920_rgb.copy().convert("RGBA")
    dx0, dy0, dx1, dy1 = 1300, 408, 1515, 890
    dw, dh = dx1 - dx0, dy1 - dy0
    door_leaf = bg_1920_rgb.crop((dx0, dy0, dx1, dy1)).convert("RGBA")

    # 1. Paint dark warm interior behind open doorway
    interior = Image.new("RGBA", (dw, dh), (18, 13, 10, 255))
    idraw = ImageDraw.Draw(interior)
    idraw.rectangle([0, 0, dw, dh], fill=(22, 15, 11, 255))
    idraw.ellipse([dw//2 - 80, dh//2 - 90, dw//2 + 80, dh//2 + 120], fill=(42, 26, 14, 255))
    bg.paste(interior, (dx0, dy0))

    # 2. Compute smooth door swing (open at 0.14 during entry u=0..0.64, swings shut u=0.64..0.88)
    if u < 0.64:
        door_frac = 0.15
    elif u < 0.88:
        k = (u - 0.64) / 0.24
        k_ease = k * k * (3 - 2 * k)
        door_frac = 0.15 + 0.85 * k_ease
    else:
        door_frac = 1.0

    # 3. Animate Kaka walking slowly up the steps & stepping INSIDE the doorway (u=0.0..0.64)
    if u < 0.66:
        w_u = min(1.0, u / 0.62)
        sp = smooth_walk_warp(walker_sp_rgba, t_global, phase=0.2, freq=3.5)
        # Scale down as he climbs steps toward door
        target_h = int(round(690 - 245 * w_u))
        target_w = max(1, int(round(sp.width * (target_h / sp.height))))
        sp = sp.resize((target_w, target_h), Image.Resampling.LANCZOS)

        cx = int(round(1085 + 315 * w_u))
        by = int(round(1070 - 185 * w_u)) - int(round(abs(math.sin(t_global * 3.5)) * 8.0))
        x_paste, y_paste = cx - target_w // 2, by - target_h

        # Fade smoothly into the dark room interior once he crosses doorway threshold (w_u > 0.72)
        if w_u > 0.72:
            fade = max(0.0, 1.0 - (w_u - 0.72) / 0.28)
            sp_arr = np.array(sp, dtype=np.float32)
            sp_arr[:, :, 3] *= fade
            sp = Image.fromarray(sp_arr.astype(np.uint8), "RGBA")

        # Clip right side of Kaka against the right door jamb (x=1515) once inside doorway
        layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        layer.alpha_composite(sp, (x_paste, y_paste))
        # Warm glowing lantern aura carried in Kaka's left hand
        lan_x = x_paste + int(target_w * 0.24)
        lan_y = y_paste + int(target_h * 0.60)
        lg = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        alpha_l = int(140 * (1.0 if w_u <= 0.72 else max(0.0, 1.0 - (w_u - 0.72) / 0.28)))
        ImageDraw.Draw(lg).ellipse([lan_x - 85, lan_y - 85, lan_x + 85, lan_y + 85], fill=(255, 195, 65, alpha_l))
        layer.alpha_composite(lg.filter(ImageFilter.GaussianBlur(radius=22)))

        if w_u > 0.60:
            # Mask out pixels beyond right door frame so Kaka steps behind wall
            l_arr = np.array(layer)
            l_arr[:, dx1:, 3] = 0
            layer = Image.fromarray(l_arr, "RGBA")
        bg.alpha_composite(layer)

    # 4. Draw swinging wooden door leaf anchored on left hinge (x=dx0)
    cur_dw = max(12, int(round(dw * door_frac)))
    leaf_scaled = door_leaf.resize((cur_dw, dh), Image.Resampling.LANCZOS)
    # Slight darkening when angled open
    if door_frac < 0.98:
        la = np.array(leaf_scaled, dtype=np.float32)
        la[:, :, :3] *= (0.65 + 0.35 * door_frac)
        leaf_scaled = Image.fromarray(la.astype(np.uint8), "RGBA")
    bg.alpha_composite(leaf_scaled, (dx0, dy0))

    # 5. Porch lantern flickering warm glow
    pg = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    fl = 0.85 + 0.15 * math.sin(t_global * 16.0)
    rg = int(190 * fl)
    ImageDraw.Draw(pg).ellipse([1592 - rg, 540 - rg, 1592 + rg, 540 + rg], fill=(255, 175, 45, int(65 * fl)))
    bg.alpha_composite(pg.filter(ImageFilter.GaussianBlur(radius=28)))

    return bg.resize((1280, 720), Image.Resampling.BILINEAR)
