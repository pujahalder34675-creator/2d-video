"""
Exact 2D Articulated Puppet Walking & Running Engine
Ported directly from the user's reference action_render.py (Everyday_English_2_Minute_Preview, 0:49-0:52 walk cycle).
Supports both male (Vikram: maroon vest, navy rolled sleeves, khaki pants, brown shoes)
and female (Maya: midnight-blue saree with silver border, dark blouse, optional held brass lantern).
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def ease(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)

def rot(p, deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]], dtype=float)

def angle_deg(v):
    return math.degrees(math.atan2(v[1], v[0])) - 90.0

def ik2(a, b, l1, l2, bend=-1):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    v = b - a
    dist = max(0.01, min(l1 + l2 - 0.1, float(np.linalg.norm(v))))
    cos_a = np.clip((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0)
    th = math.atan2(v[1], v[0]) + bend * math.acos(cos_a)
    el = a + np.array([math.cos(th), math.sin(th)]) * l1
    vv = b - el
    norm = float(np.linalg.norm(vv))
    if norm > l2:
        b = el + vv / norm * l2
    return el, b

def _draw_limb_poly(d, p0, p1, w0, w1, fill, shade_fill, outline="#1f1712", lw=2):
    v = p1 - p0
    L = max(1.0, float(np.linalg.norm(v)))
    n = np.array([-v[1], v[0]]) / L
    poly = [p0 + n * w0, p1 + n * w1, p1 - n * w1, p0 - n * w0]
    pts = [tuple(q) for q in poly]
    d.polygon(pts, fill=fill)
    if shade_fill:
        sh = [p0 - n * (w0 * 0.30), p1 - n * (w1 * 0.30), p1 - n * w1, p0 - n * w0]
        d.polygon([tuple(q) for q in sh], fill=shade_fill)
    d.line(pts + [pts[0]], fill=outline, width=lw, joint="curve")

def _draw_hand(d, wrist, ang_rad, s, dir_s, fill, outline="#1f1712", lw=2):
    # Clean cartoon mitten/hand shape rotated along forearm direction
    c, sn = math.cos(ang_rad), math.sin(ang_rad)
    local_pts = [
        (-8*s, -2*s), (8*s, -2*s), (11*s, 14*s), (5*s, 24*s), (-4*s, 24*s), (-10*s, 12*s)
    ]
    pts = [(wrist[0] + px*c - py*sn, wrist[1] + px*sn + py*c) for (px, py) in local_pts]
    d.polygon(pts, fill=fill, outline=outline)

def _draw_lantern(canvas_rgba, hand_pos, t_global, s):
    # Warm glowing brass lantern swinging gently from Maya's hand
    lx, ly = float(hand_pos[0]), float(hand_pos[1]) + 28 * s
    sway = 5.0 * s * math.sin(t_global * 4.2)
    lx += sway
    # Soft warm radial glow
    glow = Image.new("RGBA", canvas_rgba.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow, "RGBA")
    gr = 68 * s
    gd.ellipse([lx - gr, ly - gr, lx + gr, ly + gr], fill=(255, 195, 75, 95))
    gd.ellipse([lx - gr*0.45, ly - gr*0.45, lx + gr*0.45, ly + gr*0.45], fill=(255, 225, 120, 155))
    canvas_rgba.alpha_composite(glow.filter(ImageFilter.GaussianBlur(radius=max(2, int(14*s)))))
    # Crisp brass lantern body
    d = ImageDraw.Draw(canvas_rgba, "RGBA")
    lw = max(1, int(round(2 * s)))
    d.line([(hand_pos[0], hand_pos[1] + 6*s), (lx, ly - 16*s)], fill="#3a2a18", width=lw)
    d.rounded_rectangle([lx - 13*s, ly - 15*s, lx + 13*s, ly + 18*s], radius=max(2, int(4*s)), fill="#ffda75", outline="#3a2814", width=lw)
    d.rectangle([lx - 16*s, ly - 19*s, lx + 16*s, ly - 13*s], fill="#6b4e2b", outline="#281c0e", width=lw)
    d.rectangle([lx - 15*s, ly + 15*s, lx + 15*s, ly + 22*s], fill="#6b4e2b", outline="#281c0e", width=lw)

def _extract_armless_torso(sp_rgba, char_style="vikram", facing_right=True):
    """
    Cleanly extracts the upper head + torso from the character's original sprite,
    masking out the static painted side arms below the shoulder line so ONLY
    the dynamic action_render.py 2-bone IK swinging arms appear!
    """
    w, h = sp_rgba.size
    uh = int(h * (0.58 if char_style == "vikram" else 0.56))
    torso = sp_rgba.crop((0, 0, w, uh)).copy()
    arr = np.array(torso, dtype=np.uint8)
    th, tw = arr.shape[:2]
    if char_style == "vikram":
        y_arm = int(th * 0.36)
        arr[y_arm:, :int(tw * 0.25), 3] = 0
        arr[y_arm:, int(tw * 0.75):, 3] = 0
    else:
        # Maya (3/4 left facing in original sprite)
        y_arm = int(th * 0.42)
        arr[y_arm:, :int(tw * 0.22), 3] = 0
        arr[y_arm:, int(tw * 0.78):, 3] = 0
    out = Image.fromarray(arr, "RGBA")
    # Original vikram & maya_human face left; flip if walking right!
    if facing_right:
        out = out.transpose(Image.FLIP_LEFT_RIGHT)
    return out

def render_action_puppet(
    canvas_rgba,
    sp_rgba,
    cx,
    ground_y,
    scale_h,
    t_global,
    char_style="vikram",
    running=False,
    facing_right=True,
    hold_lantern=False,
):
    """
    Exact action_render.py (0:49-0:52) 2-bone IK walking/running puppet:
      - Ground contact shadow
      - Far & Near 2-bone IK legs (stance q < 0.62, swing q >= 0.62 with sine lift, dual-tone shading, knee crease, angled shoe)
      - Pelvis / saree lower-drape skirt bridge
      - Far 2-bone IK swinging arm BEHIND torso
      - Armless torso + head with natural forward lean & stride nod
      - Near 2-bone IK swinging arm IN FRONT of torso (or holding brass lantern!)
    """
    s = scale_h / 720.0
    freq = 2.35 if running else 1.48
    stride = (165.0 if running else 112.0) * s
    lift_max = (65.0 if running else 46.0) * s
    l1, l2 = 152.0 * s, 148.0 * s
    phase = t_global * freq
    bob = abs(math.sin(phase * math.pi)) * (14.0 if running else 7.5) * s
    hip_y = ground_y - (l1 + l2) * 0.90 + bob
    dir_s = 1.0 if facing_right else -1.0
    lw = max(2, int(round(2.5 * s)))

    # Style palette
    if char_style == "maya":
        leg_near, leg_far = "#1e273d", "#151c2e"
        leg_shade_near, leg_shade_far = "#161d30", "#101524"
        shoe_col = "#3a2820"
        sleeve_near, sleeve_far = "#1e273d", "#151c2e"
        skin_near, skin_far = "#dba075", "#c2875e"
    else:
        leg_near, leg_far = "#dfbd91", "#cdaa80"
        leg_shade_near, leg_shade_far = "#caa577", "#b59168"
        shoe_col = "#4f3624"
        sleeve_near, sleeve_far = "#2d3b52", "#202b3d"
        skin_near, skin_far = "#d99564", "#bf7d4f"

    # 1. Soft ground shadow (action_render.py shadow())
    sh = Image.new("RGBA", canvas_rgba.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([cx - 72*s, ground_y - 11*s, cx + 72*s, ground_y + 11*s], fill=(0, 0, 0, 125))
    canvas_rgba.alpha_composite(sh.filter(ImageFilter.GaussianBlur(radius=5)))

    d = ImageDraw.Draw(canvas_rgba, "RGBA")

    # 2. Far & Near 2-bone IK legs (exact action_render.py q<0.62 stance / q>=0.62 swing!)
    leg_polys = {}
    for side in ("far", "near"):
        q = (phase + (0.0 if side == "near" else 0.5)) % 1.0
        off = (-20.0 if side == "far" else 20.0) * s * dir_s
        hip = np.array([cx + off, hip_y], float)
        if q < 0.62:
            dx = stride * (0.5 - q / 0.62) * dir_s
            lift = 0.0
        else:
            u = (q - 0.62) / 0.38
            dx = stride * (-0.5 + ease(u)) * dir_s
            lift = lift_max * math.sin(math.pi * u)
        ankle = np.array([cx + off + dx, ground_y - 18.0*s - lift], float)
        knee, ankle = ik2(hip, ankle, l1, l2, bend=-1 if facing_right else 1)

        aa = angle_deg(knee - hip)
        bb = angle_deg(ankle - knee)
        v1 = knee - hip
        v2 = ankle - knee
        n1 = np.array([-v1[1], v1[0]]) / max(1.0, float(np.linalg.norm(v1)))
        n2 = np.array([-v2[1], v2[0]]) / max(1.0, float(np.linalg.norm(v2)))
        nm = n1 + n2
        nm /= max(0.1, float(np.linalg.norm(nm)))

        w_hip = (38.0 if char_style == "maya" else 28.0) * s
        w_knee = (28.0 if char_style == "maya" else 23.0) * s
        w_ank = (23.0 if char_style == "maya" else 17.0) * s
        poly = [hip + n1*w_hip, knee + nm*w_knee, ankle + n2*w_ank, ankle - n2*w_ank, knee - nm*w_knee, hip - n1*w_hip]
        pts = [tuple(p) for p in poly]
        d.polygon(pts, fill=leg_far if side == "far" else leg_near)
        shade_poly = [hip - n1*(w_hip*0.42), knee - nm*(w_knee*0.42), ankle - n2*(w_ank*0.42), ankle - n2*w_ank, knee - nm*w_knee, hip - n1*w_hip]
        d.polygon([tuple(p) for p in shade_poly], fill=leg_shade_far if side == "far" else leg_shade_near)
        d.line(pts + [pts[0]], fill="#1a1512", width=lw, joint="curve")
        # Silver saree hem border for Maya!
        if char_style == "maya":
            d.line([tuple(ankle + n2*w_ank), tuple(ankle - n2*w_ank)], fill="#b8c4d6", width=max(2, int(round(3*s))))
        elif abs(aa - bb) > 14:
            d.line([tuple(knee + nm*14*s), tuple(knee - nm*8*s + np.array([0, 4])*s)], fill="#8a6d4b", width=max(1, int(round(2*s))))

        # Articulated shoe/foot
        foot_ang = math.radians(max(-14.0, min(14.0, bb * 0.25)))
        cf, sf = math.cos(foot_ang), math.sin(foot_ang)
        sx, sy = ankle
        shoe_local = [(-15*s*dir_s, -5*s), (34*s*dir_s, 1*s), (35*s*dir_s, 16*s), (-17*s*dir_s, 16*s)]
        shoe = [(sx + px*cf - py*sf, sy + px*sf + py*cf) for (px, py) in shoe_local]
        d.polygon(shoe, fill=shoe_col, outline="#16100c")
        leg_polys[side] = (hip, knee, ankle)

    # 3. Seamless pelvis / saree skirt drape joining hips
    if char_style == "maya":
        # Flowing dark-blue saree hip drape
        drape = [
            (cx - 38*s, hip_y - 24*s), (cx + 38*s, hip_y - 24*s),
            (cx + 46*s, hip_y + 42*s), (cx - 46*s, hip_y + 42*s)
        ]
        d.polygon(drape, fill=leg_near, outline="#141824")
        d.line([(cx - 34*s, hip_y - 18*s), (cx + 38*s, hip_y + 34*s)], fill="#b8c4d6", width=max(2, int(round(2.5*s))))
    else:
        d.ellipse([cx - 35*s, hip_y - 24*s, cx + 35*s, hip_y + 24*s], fill=leg_near, outline="#1a1512", width=lw)

    # 4. Arm helper (exact action_render.py 2-bone IK swinging arms!)
    lean_deg = (-11.0 if running else -5.0) * dir_s
    lean_rad = math.radians(lean_deg)
    def draw_arm(side):
        sh_off_x = (22.0 if side == "far" else -24.0) * s * dir_s
        sh_off_y = -186.0 * s
        sh = np.array([
            cx + sh_off_x * math.cos(lean_rad) - sh_off_y * math.sin(lean_rad),
            hip_y + sh_off_x * math.sin(lean_rad) + sh_off_y * math.cos(lean_rad)
        ], float)
        amp = 42.0 if running else 28.0
        swing = amp * math.sin(phase * math.tau) * (1.0 if side == "near" else -1.0)
        if hold_lantern and side == "near":
            # Hold arm forward carrying the glowing brass lantern!
            wrist = sh + np.array([115.0 * s * dir_s, 96.0 * s + 6.0 * s * math.sin(phase * math.tau)])
        else:
            reach = (152.0 if running else 188.0) * s
            ang_r = math.radians(swing * dir_s + lean_deg)
            wrist = sh + np.array([-math.sin(ang_r) * reach, math.cos(ang_r) * reach])
            if running:
                wrist += np.array([28.0 * s * dir_s, -38.0 * s])
        al1, al2 = 104.0 * s, 96.0 * s
        el, wrist = ik2(sh, wrist, al1, al2, bend=1 if facing_right else -1)
        sl_c = sleeve_far if side == "far" else sleeve_near
        sk_c = skin_far if side == "far" else skin_near
        # Short blouse sleeve for Maya vs rolled sleeve for Vikram
        if char_style == "maya":
            mid_sleeve = sh + (el - sh) * 0.52
            _draw_limb_poly(d, sh, mid_sleeve, 17*s, 14*s, sl_c, None, outline="#141824", lw=lw)
            _draw_limb_poly(d, mid_sleeve, el, 13*s, 11*s, sk_c, None, outline="#241a14", lw=lw)
        else:
            _draw_limb_poly(d, sh, el, 18*s, 15*s, sl_c, None, outline="#161b24", lw=lw)
        er = 11.5 * s if char_style == "maya" else 13.5 * s
        d.ellipse([el[0]-er, el[1]-er, el[0]+er, el[1]+er], fill=sk_c, outline="#241a14", width=max(1, lw-1))
        _draw_limb_poly(d, el, wrist, 11.5*s if char_style == "maya" else 13*s, 8.5*s if char_style == "maya" else 10*s, sk_c, None, outline="#241a14", lw=lw)
        fa_ang = math.atan2(wrist[1] - el[1], wrist[0] - el[0]) - math.pi / 2.0
        _draw_hand(d, wrist, fa_ang, s, dir_s, sk_c, outline="#241a14", lw=max(1, lw-1))
        return wrist

    # Far arm BEHIND torso
    draw_arm("far")

    # 5. Armless torso + head from original sprite
    torso = _extract_armless_torso(sp_rgba, char_style=char_style, facing_right=facing_right)
    target_th = int(round(scale_h * 0.58))
    target_tw = max(1, int(round(torso.width * (target_th / torso.height))))
    torso = torso.resize((target_tw, target_th), Image.Resampling.LANCZOS)
    nod = 2.0 * math.sin(phase * math.tau)
    torso = torso.rotate(lean_deg + nod * 0.4, resample=Image.Resampling.BICUBIC, expand=True)
    canvas_rgba.alpha_composite(torso, (int(round(cx - torso.width / 2 + 4*s*dir_s)), int(round(hip_y - torso.height + 58*s))))

    # 6. Near arm IN FRONT of torso
    near_wrist = draw_arm("near")
    if hold_lantern:
        _draw_lantern(canvas_rgba, near_wrist, t_global, s)
    return canvas_rgba
