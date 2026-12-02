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

def _ik2(a, b, l1, l2, bend=-1):
    a = np.asarray(a, float); b = np.asarray(b, float)
    v = b - a
    dist = max(0.01, min(l1 + l2 - 0.1, float(np.linalg.norm(v))))
    cos_t = np.clip((l1*l1 + dist*dist - l2*l2) / (2 * l1 * dist), -1.0, 1.0)
    th = math.atan2(v[1], v[0]) + bend * math.acos(cos_t)
    el = a + np.array([math.cos(th), math.sin(th)]) * l1
    vv = b - el; n = float(np.linalg.norm(vv))
    if n > l2: b = el + vv / n * l2
    return el, b

def _ease(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)

def _angle_deg(v):
    return math.degrees(math.atan2(v[1], v[0])) - 90.0

def _draw_tapered_limb(d, p0, p1, w0, w1, fill, shade_fill, outline="#241c16", line_w=2):
    v = p1 - p0
    L = max(1.0, float(np.linalg.norm(v)))
    n = np.array([-v[1], v[0]]) / L
    poly = [p0 + n*w0, p1 + n*w1, p1 - n*w1, p0 - n*w0]
    pts = [tuple(q) for q in poly]
    d.polygon(pts, fill=fill)
    if shade_fill:
        sh = [p0 - n*(w0*0.35), p1 - n*(w1*0.35), p1 - n*w1, p0 - n*w0]
        d.polygon([tuple(q) for q in sh], fill=shade_fill)
    d.line(pts + [pts[0]], fill=outline, width=line_w, joint="curve")

def render_ik_locomotion(canvas_rgba, upper_sp_rgba, cx, ground_y, scale_h, t_global, running=False, facing_right=True, pant_color="#dfbd91", pant_dark="#c5a176", shoe_color="#4f3624", sleeve_color="#2d3b52", sleeve_dark="#202b3d", skin_color="#d99564", skin_dark="#bf7d4f"):
    """
    Full-body articulated 2-bone IK walking & running puppet ported directly from action_render.py (0:49-0:52)!
    Draws:
      1. Ground contact shadow
      2. Articulated far & near 2-bone IK legs with dual-tone shading + knee crease + angled shoes + pelvis
      3. Far 2-bone IK swinging arm (upper sleeve + elbow + forearm + hand) BEHIND torso
      4. Clean armless torso + head from character sprite with natural forward lean & stride nod
      5. Near 2-bone IK swinging arm IN FRONT of torso (swinging opposite to legs!)
    """
    s = scale_h / 720.0
    freq = 2.35 if running else 1.45
    stride = (158.0 if running else 104.0) * s
    lift_max = (64.0 if running else 42.0) * s
    l1, l2 = 148.0 * s, 145.0 * s
    phase = t_global * freq
    bob = abs(math.sin(phase * math.pi)) * (14.0 if running else 7.0) * s
    hip_y = ground_y - (l1 + l2) * 0.90 + bob
    dir_s = 1.0 if facing_right else -1.0
    lw = max(2, int(round(2.6 * s)))

    # 1. Ground contact shadow
    sh = Image.new("RGBA", canvas_rgba.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([cx - 68*s, ground_y - 11*s, cx + 68*s, ground_y + 11*s], fill=(0, 0, 0, 115))
    canvas_rgba.alpha_composite(sh.filter(ImageFilter.GaussianBlur(radius=5)))

    d = ImageDraw.Draw(canvas_rgba, "RGBA")

    # 2. Far & near 2-bone IK legs (exact action_render.py stance/swing + dual-tone shade + knee crease)
    for side in ("far", "near"):
        q = (phase + (0.0 if side == "near" else 0.5)) % 1.0
        off = (-18.0 if side == "far" else 18.0) * s * dir_s
        hip = np.array([cx + off, hip_y], float)
        if q < 0.60:
            dx = stride * (0.5 - q / 0.60) * dir_s
            lift = 0.0
        else:
            u = (q - 0.60) / 0.40
            dx = stride * (-0.5 + _ease(u)) * dir_s
            lift = lift_max * math.sin(math.pi * u)
        ankle = np.array([cx + off + dx, ground_y - 18.0*s - lift], float)
        knee, ankle = _ik2(hip, ankle, l1, l2, bend=-1 if facing_right else 1)

        aa = _angle_deg(knee - hip)
        bb = _angle_deg(ankle - knee)
        v1 = knee - hip; v2 = ankle - knee
        n1 = np.array([-v1[1], v1[0]]) / max(1.0, float(np.linalg.norm(v1)))
        n2 = np.array([-v2[1], v2[0]]) / max(1.0, float(np.linalg.norm(v2)))
        nm = n1 + n2; nm /= max(0.1, float(np.linalg.norm(nm)))

        poly = [hip + n1*28*s, knee + nm*23*s, ankle + n2*17*s, ankle - n2*17*s, knee - nm*23*s, hip - n1*28*s]
        pts = [tuple(p) for p in poly]
        base_c = pant_dark if side == "far" else pant_color
        sh_c = "#b39068" if side == "far" else "#cca87b"
        d.polygon(pts, fill=base_c)
        # Dual-tone leg shading (exact action_render.py style!)
        shade_poly = [hip - n1*12*s, knee - nm*11*s, ankle - n2*8*s, ankle - n2*17*s, knee - nm*22*s, hip - n1*27*s]
        d.polygon([tuple(p) for p in shade_poly], fill=sh_c)
        d.line(pts + [pts[0]], fill="#241c16", width=lw, joint="curve")
        if abs(aa - bb) > 14:
            d.line([tuple(knee + nm*14*s), tuple(knee - nm*8*s + np.array([0, 4])*s)], fill="#8a6d4b", width=max(1, int(round(2*s))))

        # Angled shoe/foot matching calf angle (action_render.py foot pitch)
        foot_ang = math.radians(max(-16.0, min(16.0, bb * 0.28)))
        cf, sf = math.cos(foot_ang), math.sin(foot_ang)
        sx, sy = ankle
        shoe_local = [(-16*s*dir_s, -6*s), (34*s*dir_s, 1*s), (36*s*dir_s, 17*s), (-18*s*dir_s, 17*s)]
        shoe = [(sx + px*cf - py*sf, sy + px*sf + py*cf) for (px, py) in shoe_local]
        d.polygon(shoe, fill=shoe_color, outline="#18120e")

    # Pelvis bridge joining both hips seamlessly
    d.ellipse([cx - 34*s, hip_y - 24*s, cx + 34*s, hip_y + 24*s], fill=pant_color, outline="#241c16", width=lw)

    # Helper to draw 2-bone IK articulated swinging arm (exact action_render.py arm()!)
    lean_deg = (-11.0 if running else -5.0) * dir_s
    lean_rad = math.radians(lean_deg)
    def draw_arm(side):
        sh_off_x = (22.0 if side == "far" else -24.0) * s * dir_s
        sh_off_y = -188.0 * s
        # Rotate shoulder offset by torso lean
        sh = np.array([
            cx + sh_off_x * math.cos(lean_rad) - sh_off_y * math.sin(lean_rad),
            hip_y + sh_off_x * math.sin(lean_rad) + sh_off_y * math.cos(lean_rad)
        ], float)
        amp = 42.0 if running else 26.0
        swing = amp * math.sin(phase * math.tau) * (1.0 if side == "near" else -1.0)
        # Bend arm naturally during running/walking
        arm_reach = (155.0 if running else 182.0) * s
        ang_rad = math.radians(swing * dir_s + lean_deg)
        wrist = sh + np.array([-math.sin(ang_rad) * arm_reach, math.cos(ang_rad) * arm_reach])
        if running:
            wrist += np.array([28.0 * s * dir_s, -36.0 * s])
        al1, al2 = 104.0 * s, 96.0 * s
        el, wrist = _ik2(sh, wrist, al1, al2, bend=1 if facing_right else -1)
        sl_c = sleeve_dark if side == "far" else sleeve_color
        sk_c = skin_dark if side == "far" else skin_color
        # Upper arm (rolled dark navy sleeve)
        _draw_tapered_limb(d, sh, el, 18*s, 15*s, sl_c, None, outline="#181c24", line_w=lw)
        # Elbow skin joint
        er = 13.5 * s
        d.ellipse([el[0]-er, el[1]-er, el[0]+er, el[1]+er], fill=sk_c, outline="#241c16", width=max(1, lw-1))
        # Forearm (skin)
        _draw_tapered_limb(d, el, wrist, 13*s, 10*s, sk_c, None, outline="#241c16", line_w=lw)
        # Hand
        hr = 13.0 * s
        d.ellipse([wrist[0]-hr, wrist[1]-hr*0.85, wrist[0]+hr, wrist[1]+hr*0.85], fill=sk_c, outline="#241c16", width=max(1, lw-1))

    # 3. Far swinging arm BEHIND torso
    draw_arm("far")

    # 4. Clean armless torso + head (trim outer sleeve columns below neck so ONLY dynamic IK arms appear!)
    uh = int(upper_sp_rgba.height * 0.59)
    torso = upper_sp_rgba.crop((0, 0, upper_sp_rgba.width, uh)).copy()
    t_arr = np.array(torso, dtype=np.uint8)
    th, tw = t_arr.shape[:2]
    # Mask out static outer arms below shoulder line (y > 44% of torso height) outside central vest width (22%..78%)
    y_arm0 = int(th * 0.36)
    x_left_cut = int(tw * 0.23)
    x_right_cut = int(tw * 0.77)
    t_arr[y_arm0:, :x_left_cut, 3] = 0
    t_arr[y_arm0:, x_right_cut:, 3] = 0
    torso = Image.fromarray(t_arr, "RGBA")
    if facing_right:
        torso = torso.transpose(Image.FLIP_LEFT_RIGHT)
    target_th = int(round(scale_h * 0.58))
    target_tw = max(1, int(round(torso.width * (target_th / torso.height))))
    torso = torso.resize((target_tw, target_th), Image.Resampling.LANCZOS)
    torso = torso.rotate(lean_deg, resample=Image.Resampling.BICUBIC, expand=True)
    canvas_rgba.alpha_composite(torso, (int(round(cx - torso.width / 2 + 4*s*dir_s)), int(round(hip_y - torso.height + 56*s))))

    # 5. Near swinging arm IN FRONT of torso
    draw_arm("near")
    return canvas_rgba

def render_shrine_door_entry(bg_1920_rgb, walker_sp_rgba, u, t_global):
    """
    Animates a back-view character (maya_back or vikram_back) walking FORWARD up the stone steps
    into the brand-new Kalighat Stone Ruin Shrine arched double doorway, then closing the doors!
    Door box in 1920x1080 kalighat_ruin_shrine.png: x=1330..1625, y=365..885.
    """
    bg = bg_1920_rgb.copy().convert("RGBA")
    dx0, dy0, dx1, dy1 = 1335, 375, 1620, 880
    dw, dh = dx1 - dx0, dy1 - dy0
    door_leaf = bg_1920_rgb.crop((dx0, dy0, dx1, dy1)).convert("RGBA")

    # Dark eerie interior behind open arched stone doorway
    interior = Image.new("RGBA", (dw, dh), (14, 10, 9, 255))
    idraw = ImageDraw.Draw(interior)
    idraw.ellipse([dw//2 - 90, dh//2 - 110, dw//2 + 90, dh//2 + 130], fill=(34, 20, 12, 255))
    # Arch mask so stone arch top remains intact!
    arch_mask = Image.new("L", (dw, dh), 0)
    ad = ImageDraw.Draw(arch_mask)
    ad.rectangle([0, dw//2, dw, dh], fill=255)
    ad.ellipse([0, 0, dw, dw], fill=255)
    bg.paste(interior, (dx0, dy0), arch_mask)

    if u < 0.64:
        door_frac = 0.14
    elif u < 0.88:
        k = (u - 0.64) / 0.24
        door_frac = 0.14 + 0.86 * (k * k * (3 - 2 * k))
    else:
        door_frac = 1.0

    if u < 0.66:
        w_u = min(1.0, u / 0.62)
        sp = smooth_walk_warp(walker_sp_rgba, t_global, phase=0.2, freq=3.4)
        target_h = int(round(680 - 235 * w_u))
        target_w = max(1, int(round(sp.width * (target_h / sp.height))))
        sp = sp.resize((target_w, target_h), Image.Resampling.LANCZOS)
        cx = int(round(1150 + 325 * w_u))
        by = int(round(1070 - 185 * w_u)) - int(round(abs(math.sin(t_global * 3.4)) * 7.0))
        x_paste, y_paste = cx - target_w // 2, by - target_h
        if w_u > 0.72:
            fade = max(0.0, 1.0 - (w_u - 0.72) / 0.28)
            sa = np.array(sp, dtype=np.float32); sa[:,:,3] *= fade
            sp = Image.fromarray(sa.astype(np.uint8), "RGBA")
        layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        layer.alpha_composite(sp, (x_paste, y_paste))
        if w_u > 0.58:
            la = np.array(layer); la[:, dx1:, 3] = 0
            layer = Image.fromarray(la, "RGBA")
        bg.alpha_composite(layer)

    # Swinging iron-studded wooden door leaf (arched)
    cur_dw = max(14, int(round(dw * door_frac)))
    leaf_scaled = door_leaf.resize((cur_dw, dh), Image.Resampling.LANCZOS)
    leaf_mask = arch_mask.resize((cur_dw, dh), Image.Resampling.LANCZOS)
    if door_frac < 0.98:
        la = np.array(leaf_scaled, dtype=np.float32)
        la[:,:,:3] *= (0.65 + 0.35 * door_frac)
        leaf_scaled = Image.fromarray(la.astype(np.uint8), "RGBA")
    bg.paste(leaf_scaled, (dx0, dy0), leaf_mask)

    # Flickering brass diya glow beside doorway (x=1665, y=545)
    pg = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    fl = 0.85 + 0.15 * math.sin(t_global * 15.0)
    rg = int(185 * fl)
    ImageDraw.Draw(pg).ellipse([1665 - rg, 545 - rg, 1665 + rg, 545 + rg], fill=(255, 175, 45, int(68 * fl)))
    bg.alpha_composite(pg.filter(ImageFilter.GaussianBlur(radius=28)))
    return bg.resize((1280, 720), Image.Resampling.BILINEAR)
