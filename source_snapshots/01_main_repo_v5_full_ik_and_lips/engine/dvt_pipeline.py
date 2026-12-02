"""
Reusable Dark-Village-Toons Style 2D Cel-Shaded Episode Engine (v3 Storm + Stride + Natural Mouth)
100% CPU deterministic Python (Pillow + NumPy + Rhubarb Lip Sync + FFmpeg).
"""
import os, json, math, subprocess, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import sys
sys.path.insert(0, os.path.dirname(__file__))
from living_bg import smooth_walk_warp, animate_dholak_courtyard, render_hut_door_entry, render_shrine_door_entry, render_ik_locomotion

W, H = 1280, 720
FPS = 30
_CACHE = {}

def _load_assets(dvt_dir):
    if _CACHE.get("_dir") == dvt_dir:
        return _CACHE
    _CACHE.clear()
    _CACHE["_dir"] = dvt_dir
    with open(f"{dvt_dir}/char_rig_meta.json") as f:
        _CACHE["rig_meta"] = json.load(f)
    _CACHE["chars"] = {}
    for name, meta in _CACHE["rig_meta"].items():
        sp_p = meta["sprite"] if os.path.isabs(meta["sprite"]) else os.path.join(dvt_dir, meta["sprite"])
        if not os.path.exists(sp_p): sp_p = os.path.join(dvt_dir, "chars", os.path.basename(meta["sprite"]))
        if os.path.exists(sp_p):
            _CACHE["chars"][name] = Image.open(sp_p).convert("RGBA")

    _CACHE["bgs"] = {}
    bg_dir = f"{dvt_dir}/bgs"
    for fn in sorted(os.listdir(bg_dir)):
        if fn.endswith((".png", ".jpg", ".jpeg")):
            _CACHE["bgs"][os.path.splitext(fn)[0]] = Image.open(f"{bg_dir}/{fn}").convert("RGB")

    if "night_road_scroll" in _CACHE["bgs"]:
        road = _CACHE["bgs"]["night_road_scroll"]
        road_flip = road.transpose(Image.FLIP_LEFT_RIGHT)
        tile = Image.new("RGB", (road.width * 2, road.height))
        tile.paste(road, (0, 0))
        tile.paste(road_flip, (road.width, 0))
        _CACHE["road_tile"] = tile

    props_dir = f"{dvt_dir}/props"
    _CACHE["props"] = {}
    if os.path.isdir(props_dir):
        for fn in os.listdir(props_dir):
            if fn.endswith(".png"):
                _CACHE["props"][fn[:-4]] = Image.open(f"{props_dir}/{fn}").convert("RGBA")

    _CACHE["car"] = _CACHE["props"].get("blue_hatchback_left")
    _CACHE["w_front"] = _CACHE["props"].get("car_wheel_front")
    _CACHE["w_rear"] = _CACHE["props"].get("car_wheel_rear")

    vmeta_p = f"{dvt_dir}/vehicle_meta.json"
    if os.path.exists(vmeta_p):
        with open(vmeta_p) as f:
            _CACHE["vmeta"] = json.load(f)
    else:
        _CACHE["vmeta"] = {"front": [223, 366, 86], "rear": [973, 366, 86]}

    _CACHE["rhubarb"] = {}
    rh_dir = f"{dvt_dir}/rhubarb"
    if os.path.isdir(rh_dir):
        for fn in os.listdir(rh_dir):
            if fn.endswith(".json"):
                with open(f"{rh_dir}/{fn}") as f:
                    _CACHE["rhubarb"][fn[:-5]] = json.load(f).get("mouthCues", [])
    return _CACHE

def _get_viseme(cues, local_t):
    for c in cues:
        if c["start"] <= local_t < c["end"]:
            return c["value"]
    return "X"

def _apply_walk_stride(sp, t_global, phase=0.0, stride_freq=7.2):
    """Genuine 2-legged alternating walk/stride animation on walking sprites."""
    arr = np.array(sp, dtype=np.uint8)
    sh, sw = arr.shape[:2]
    hip_y = int(sh * 0.56)
    mid_x = int(sw * 0.50)

    s = math.sin(t_global * stride_freq + phase)
    l_lift = max(0.0, s) * 20.0
    r_lift = max(0.0, -s) * 20.0
    l_dx = int(round(s * 8.0))
    r_dx = int(round(-s * 8.0))

    out = np.zeros_like(arr)
    torso_dx = int(round(s * 3.0))
    if torso_dx >= 0:
        out[:hip_y, torso_dx:] = arr[:hip_y, :sw - torso_dx]
    else:
        out[:hip_y, :sw + torso_dx] = arr[:hip_y, -torso_dx:]

    # Left leg stride
    l_dy = int(round(l_lift))
    src_l = arr[hip_y:, :mid_x]
    lh, lw = src_l.shape[:2]
    dst_y0 = max(hip_y - 4, hip_y - l_dy)
    copy_h = min(lh, sh - dst_y0)
    if copy_h > 0:
        x_dst0, x_src0 = max(0, l_dx), max(0, -l_dx)
        cw = min(lw - x_src0, mid_x - x_dst0)
        if cw > 0:
            out[dst_y0:dst_y0+copy_h, x_dst0:x_dst0+cw] = src_l[:copy_h, x_src0:x_src0+cw]

    # Right leg stride
    r_dy = int(round(r_lift))
    src_r = arr[hip_y:, mid_x:]
    rh, rw = src_r.shape[:2]
    dst_ry0 = max(hip_y - 4, hip_y - r_dy)
    copy_rh = min(rh, sh - dst_ry0)
    if copy_rh > 0:
        x_dst0, x_src0 = max(mid_x, mid_x + r_dx), max(0, -r_dx)
        cw = min(rw - x_src0, sw - x_dst0)
        if cw > 0:
            out[dst_ry0:dst_ry0+copy_rh, x_dst0:x_dst0+cw] = src_r[:copy_rh, x_src0:x_src0+cw]

    return Image.fromarray(out, "RGBA").rotate(s * 2.0, resample=Image.Resampling.BICUBIC)

def _render_character(char_key, t_global, local_t, viseme="X", expression="neutral", mirror=False, scale_h=720, night_tint=0.92, walk_stride=False, phase=0.0):
    cache = _CACHE
    meta = cache["rig_meta"][char_key]
    orig_sp = cache["chars"][char_key]
    sp = orig_sp.copy()

    if walk_stride:
        sp = smooth_walk_warp(sp, t_global, phase=phase, freq=3.4)

    if meta.get("eyes") or meta.get("mouth"):
        sr, sg, sb = meta["skin_rgb"]
        dark_line = (max(0, sr - 125), max(0, sg - 105), max(0, sb - 82), 255)
        lip_outline = (max(0, sr - 62), max(0, sg - 56), max(0, sb - 44), 255)
        orig_alpha_np = np.array(orig_sp.getchannel("A"), dtype=np.float32) / 255.0

        def soft_cover(box):
            mask = Image.new("L", sp.size, 0)
            ImageDraw.Draw(mask).ellipse(box, fill=255)
            blurred = np.array(mask.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32)
            # Clip strictly inside the character sprite silhouette so skin NEVER bleeds onto background!
            clipped = np.clip(blurred * np.where(orig_alpha_np > 0.75, 1.0, 0.0), 0, 255).astype(np.uint8)
            patch = Image.new("RGBA", sp.size, (sr, sg, sb, 255))
            patch.putalpha(Image.fromarray(clipped, "L"))
            sp.alpha_composite(patch)

        # 1. Natural feathered eyelid blink (modeled directly on action_render.py, alpha-clipped!)
        if meta.get("eyes"):
            bp = meta.get("blink_period", 4.1)
            bo = meta.get("blink_offset", 1.2)
            phase_b = (t_global + bo) % bp
            if expression == "eyes_closed" or phase_b < 0.12:
                for (ex, ey, rx, ry) in meta["eyes"]:
                    soft_cover((ex - rx - 3, ey - ry - 2, ex + rx + 3, ey + ry + 2))
                    ImageDraw.Draw(sp, "RGBA").arc(
                        (ex - rx, ey - max(1, ry // 3), ex + rx, ey + max(4, ry // 2 + 2)),
                        start=8, end=172, fill=dark_line, width=2
                    )

        # 2. Natural feathered Rhubarb lip-sync (modeled directly on action_render.py, alpha-clipped!)
        if meta.get("mouth"):
            mx, my, mrx, mry = meta["mouth"]
            if meta.get("fang_mouth"):
                # Demons already have open fanged mouths — subtly modulate dark throat depth on speech without erasing fangs
                if viseme not in ("X", "A"):
                    d = ImageDraw.Draw(sp, "RGBA")
                    sc = {"B": 0.45, "C": 0.72, "D": 0.90, "E": 0.65, "F": 0.55, "G": 0.50, "H": 0.75}.get(viseme, 0.65)
                    rx_d = max(4, int(mrx * 0.62 * sc))
                    ry_d = max(3, int(mry * 0.55 * sc))
                    d.ellipse((mx - rx_d, my - ry_d // 2 + 2, mx + rx_d, my + ry_d + 2), fill=(42, 8, 12, 165))
            elif expression == "smile" and viseme in ("X", "A"):
                soft_cover((mx - mrx - 1, my - mry - 1, mx + mrx + 1, my + mry + 2))
                ImageDraw.Draw(sp, "RGBA").arc((mx - mrx + 1, my - mry, mx + mrx - 1, my + mry + 1), start=15, end=165, fill=dark_line, width=2)
            elif viseme not in ("X", "A"):
                must_box = (max(0, mx - mrx - 14), max(0, my - 20), min(sp.width, mx + mrx + 14), max(1, my - 2))
                must_crop = orig_sp.crop(must_box) if meta.get("mustache_overlap") else None
                soft_cover((mx - mrx - 2, my - mry - 1, mx + mrx + 2, my + mry + 2))
                d = ImageDraw.Draw(sp, "RGBA")
                mw, mh = {
                    "B": (0.72, 0.48),
                    "C": (0.74, 0.85),
                    "D": (0.70, 1.10),
                    "E": (0.50, 0.86),
                    "F": (0.42, 0.80),
                    "G": (0.70, 0.52),
                    "H": (0.66, 0.78),
                }.get(viseme, (0.68, 0.72))
                rx_d = max(4, int(round(mrx * mw)))
                ry_d = max(3, int(round(mry * mh)))
                # Soft warm terracotta/maroon open mouth (exact action_render.py palette)
                d.ellipse((mx - rx_d, my - ry_d // 2, mx + rx_d, my + ry_d), fill=(122, 58, 48, 255), outline=lip_outline, width=1)
                # Subtle lower tongue/lip warmth on open vowels
                if viseme in ("C", "D", "H") and ry_d >= 5:
                    d.ellipse((mx - int(rx_d * 0.55), my + 1, mx + int(rx_d * 0.55), my + ry_d - 1), fill=(158, 78, 68, 220))
                # Thin 1px curved upper teeth highlight only when mouth is open enough (never an oversized white bar!)
                if viseme in ("B", "C", "D", "G", "H") and ry_d >= 4:
                    d.line((mx - rx_d + 3, my - ry_d // 2 + 1, mx + rx_d - 3, my - ry_d // 2 + 1), fill=(255, 246, 230, 215), width=1)
                if must_crop is not None:
                    sp.alpha_composite(must_crop, (must_box[0], must_box[1]))

    if mirror:
        sp = sp.transpose(Image.FLIP_LEFT_RIGHT)

    if night_tint < 0.99:
        arr = np.array(sp, dtype=np.float32)
        arr[:,:,0] *= night_tint * 0.94
        arr[:,:,1] *= night_tint * 0.99
        arr[:,:,2] *= min(1.06, night_tint * 1.09)
        sp = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")

    new_w = max(1, int(round(sp.width * (scale_h / sp.height))))
    return sp.resize((new_w, int(round(scale_h))), Image.Resampling.LANCZOS)

def _apply_wind_sway(canvas_rgb, t_global, strength=1.0):
    arr = np.array(canvas_rgb, dtype=np.uint8)
    ys = np.arange(H, dtype=np.float32)
    weight = np.clip((0.72 * H - ys) / (0.72 * H), 0.0, 1.0) ** 1.4
    shifts = (np.sin(t_global * 2.6 + ys * 0.016) * 5.0 * strength * weight).astype(np.int32)
    out = np.empty_like(arr)
    for y in range(H):
        dx = shifts[y]
        if dx == 0:
            out[y] = arr[y]
        elif dx > 0:
            out[y, dx:] = arr[y, :W - dx]
            out[y, :dx] = arr[y, 0:1]
        else:
            out[y, :W + dx] = arr[y, -dx:]
            out[y, W + dx:] = arr[y, -1:]
    return Image.fromarray(out, "RGB")

def _apply_storm_rain(canvas_rgba, frame_idx, t_global, intensity=1.0):
    rain = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rain)
    rng = np.random.default_rng(frame_idx * 7919 + 13)
    n_drops = int(125 * intensity)
    xs = rng.integers(0, W + 140, size=n_drops)
    ys = rng.integers(-40, H, size=n_drops)
    lens = rng.integers(24, 60, size=n_drops)
    alphas = rng.integers(48, 120, size=n_drops)
    for i in range(n_drops):
        x0, y0, ln, al = int(xs[i]), int(ys[i]), int(lens[i]), int(alphas[i])
        rd.line([(x0, y0), (x0 - int(ln * 0.30), y0 + ln)], fill=(195, 222, 255, al), width=1 if ln < 42 else 2)
    canvas_rgba.alpha_composite(rain)
    lt = t_global % 6.5
    if 0.0 <= lt < 0.12:
        flash = Image.new("RGBA", (W, H), (200, 225, 255, int(38 * (1.0 - lt / 0.12))))
        canvas_rgba.alpha_composite(flash)
    return canvas_rgba

def _render_bg_ken_burns(bg_im, u, zoom0=1.0, zoom1=1.0, pan_x0=0.5, pan_x1=0.5, pan_y0=0.5, pan_y1=0.5):
    bw, bh = bg_im.size
    zoom = zoom0 + (zoom1 - zoom0) * u
    px = pan_x0 + (pan_x1 - pan_x0) * u
    py = pan_y0 + (pan_y1 - pan_y0) * u
    cw, ch = bw / zoom, bh / zoom
    x0, y0 = (bw - cw) * px, (bh - ch) * py
    return bg_im.crop((int(round(x0)), int(round(y0)), int(round(x0 + cw)), int(round(y0 + ch)))).resize((W, H), Image.Resampling.BILINEAR)

def _render_scrolling_road(local_t, speed_px=430.0):
    tile = _CACHE["road_tile"]
    tile_w = tile.width // 2
    offset = int((-local_t * speed_px) % (tile_w * 2))
    if offset + 1920 <= tile.width:
        bg_crop = tile.crop((offset, 0, offset + 1920, 1080))
    else:
        p1_w = tile.width - offset
        bg_crop = Image.new("RGB", (1920, 1080))
        bg_crop.paste(tile.crop((offset, 0, tile.width, 1080)), (0, 0))
        bg_crop.paste(tile.crop((0, 0, 1920 - p1_w, 1080)), (p1_w, 0))
    return bg_crop.resize((W, H), Image.Resampling.BILINEAR).convert("RGBA")

def _render_car_with_wheels(angle_deg, target_w=710):
    car = _CACHE["car"].copy()
    wf = _CACHE["w_front"].rotate(angle_deg, resample=Image.Resampling.BICUBIC)
    wr = _CACHE["w_rear"].rotate(angle_deg, resample=Image.Resampling.BICUBIC)
    fx, fy, fr = _CACHE["vmeta"]["front"]
    rx, ry, rr = _CACHE["vmeta"]["rear"]
    car.alpha_composite(wf, (fx - fr, fy - fr))
    car.alpha_composite(wr, (rx - rr, ry - rr))
    th = int(round(car.height * (target_w / car.width)))
    return car.resize((target_w, th), Image.Resampling.LANCZOS)

def render_frame_task(args):
    frame_idx, t_global, shot, dvt_dir = args
    cache = _load_assets(dvt_dir)
    t0, t1 = shot["start"], shot["end"]
    dur = max(0.01, t1 - t0)
    local_t = max(0.0, t_global - t0)
    u = min(1.0, local_t / dur)
    u_smooth = u * u * (3 - 2 * u) if shot.get("ease", False) else u

    stype = shot["type"]
    if stype == "driving_car":
        canvas = _render_scrolling_road(local_t, shot.get("scroll_speed", 430.0))
        car_x = shot.get("car_x", 665)
        bob = int(round(math.sin(local_t * 14.0) * 2.5))
        car_y = shot.get("car_y", 495) + bob
        car_w = shot.get("car_w", 710)
        car_sp = _render_car_with_wheels(local_t * 540.0, target_w=car_w)
        cx0, cy0 = car_x - car_sp.width // 2, car_y - car_sp.height // 2
        hx, hy = cx0 + int(car_sp.width * 0.04), cy0 + int(car_sp.height * 0.48)
        beam = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(beam)
        bd.polygon([(hx, hy - 14), (hx, hy + 18), (hx - 430, hy + 135), (hx - 460, hy + 30)], fill=(255, 224, 72, 130))
        bd.polygon([(hx, hy - 7), (hx, hy + 10), (hx - 350, hy + 98), (hx - 365, hy + 48)], fill=(255, 244, 140, 185))
        canvas.alpha_composite(beam.filter(ImageFilter.GaussianBlur(radius=10)))
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(sh).ellipse([cx0 + 45, cy0 + car_sp.height - 26, cx0 + car_sp.width - 35, cy0 + car_sp.height + 16], fill=(0, 0, 0, 145))
        canvas.alpha_composite(sh.filter(ImageFilter.GaussianBlur(radius=8)))
        canvas.alpha_composite(car_sp, (cx0, cy0))

    elif stype == "front_car_approach":
        bg_im = cache["bgs"][shot.get("bg", "village_dirt_road_night")]
        bg_f = _render_bg_ken_burns(bg_im, u, zoom0=1.0, zoom1=1.10, pan_x0=0.5, pan_x1=0.5, pan_y0=0.5, pan_y1=0.55)
        if shot.get("living_dholak", False):
            canvas = animate_dholak_courtyard(bg_f, t_global)
        else:
            if shot.get("wind_sway", False):
                bg_f = _apply_wind_sway(bg_f, t_global, shot.get("wind_strength", 1.0))
            canvas = bg_f.convert("RGBA")
        prop_name = shot.get("car_prop", "blue_car_front")
        car_f = cache["props"][prop_name]
        w0, w1 = shot.get("w0", 290), shot.get("w1", 640)
        cw = int(round(w0 + (w1 - w0) * u))
        ch = int(round(car_f.height * (cw / car_f.width)))
        car_sp = car_f.resize((cw, ch), Image.Resampling.LANCZOS)
        bob = int(round(math.sin(local_t * 16.0) * 2.5))
        cx = int(round(shot.get("x0", 640) + (shot.get("x1", 640) - shot.get("x0", 640)) * u))
        by = int(round(shot.get("y0", 545) + (shot.get("y1", 715) - shot.get("y0", 545)) * u)) + bob
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        lx, rx = cx - int(cw * 0.34), cx + int(cw * 0.34)
        hy = by - int(ch * 0.43)
        r_out, r_in = int(cw * 0.28), int(cw * 0.14)
        for gx in (lx, rx):
            gd.ellipse([gx - r_out, hy - int(r_out*0.75), gx + r_out, hy + int(r_out*0.75)], fill=(255, 224, 60, 155))
            gd.ellipse([gx - r_in, hy - int(r_in*0.75), gx + r_in, hy + int(r_in*0.75)], fill=(255, 248, 175, 215))
        canvas.alpha_composite(car_sp, (cx - cw // 2, by - ch))
        canvas.alpha_composite(glow.filter(ImageFilter.GaussianBlur(radius=22)))

    elif stype == "front_bike_approach":
        bg_im = cache["bgs"][shot.get("bg", "village_dirt_road_night")]
        bg_f = _render_bg_ken_burns(bg_im, u, zoom0=1.0, zoom1=1.12, pan_x0=0.5, pan_x1=0.5, pan_y0=0.5, pan_y1=0.55)
        canvas = bg_f.convert("RGBA")
        bf = cache["props"][shot.get("bike_prop", "bike_front_chandanpur")]
        w0, w1 = shot.get("w0", 260), shot.get("w1", 560)
        cw = int(round(w0 + (w1 - w0) * u))
        ch = int(round(bf.height * (cw / bf.width)))
        sp = bf.resize((cw, ch), Image.Resampling.LANCZOS)
        stall = shot.get("stall", False)
        jerk = int(round(math.sin(local_t * 32.0) * (10.0 if (stall and u > 0.65) else 2.5)))
        cx = 640 + (jerk if (stall and u > 0.65) else 0)
        by = int(round(shot.get("y0", 560) + (shot.get("y1", 720) - shot.get("y0", 560)) * u)) + (jerk if not stall else 0)
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hy = by - int(ch * 0.44)
        rg = int(cw * 0.32)
        ImageDraw.Draw(glow).ellipse([cx - rg, hy - int(rg*0.75), cx + rg, hy + int(rg*0.75)], fill=(255, 232, 85, 165))
        canvas.alpha_composite(sp, (cx - cw // 2, by - ch))
        canvas.alpha_composite(glow.filter(ImageFilter.GaussianBlur(radius=22)))

    elif stype == "quicksand_sink":
        bg_im = cache["bgs"][shot.get("bg", "black_swamp_close")]
        canvas = _render_bg_ken_burns(bg_im, u, zoom0=1.02, zoom1=1.10).convert("RGBA")
        ch_cfg = shot["characters"][0]
        ckey = ch_cfg["id"]
        viseme = _get_viseme(cache["rhubarb"].get(ch_cfg["rhubarb"], []), local_t) if ch_cfg.get("rhubarb") else "X"
        sp = _render_character(ckey, t_global, local_t, viseme=viseme, scale_h=ch_cfg.get("height", 960), night_tint=0.92)
        # Sink downward into the black mud line (y=485)
        mud_y = shot.get("mud_y", 485)
        sink_px = int(round(shot.get("sink0", 120) + (shot.get("sink1", 340) - shot.get("sink0", 120)) * u))
        struggle_x = int(round(math.sin(local_t * 9.0) * 8.0))
        cx = ch_cfg.get("x", 640) + struggle_x
        top_y = mud_y - sp.height + sink_px
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        layer.alpha_composite(sp, (cx - sp.width // 2, top_y))
        # Clip submerged body cleanly below bubbling mud surface!
        la = np.array(layer)
        la[mud_y:, :, 3] = 0
        canvas.alpha_composite(Image.fromarray(la, "RGBA"))
        # Draw bubbling black mud ripples around waist/chest
        rip = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rip)
        rd.ellipse([cx - 140, mud_y - 14, cx + 140, mud_y + 24], fill=(16, 18, 22, 235), outline=(55, 62, 70, 180), width=3)
        for k in range(5):
            bx = cx - 95 + k * 48 + int(math.sin(local_t * 5 + k) * 8)
            br = 6 + int(abs(math.sin(local_t * 4.5 + k * 1.3)) * 10)
            rd.ellipse([bx - br, mud_y - br//2, bx + br, mud_y + br], fill=(22, 25, 30, 230), outline=(80, 88, 96, 170), width=2)
        canvas.alpha_composite(rip)

    elif stype == "smoke_dissolve":
        bg1 = _render_bg_ken_burns(cache["bgs"][shot.get("bg", "hut_door_closed_night")], u, zoom0=1.0, zoom1=1.08)
        bg2 = _render_bg_ken_burns(cache["bgs"][shot.get("bg_after", "black_swamp_close")], u, zoom0=1.0, zoom1=1.08)
        blend = np.clip((u - 0.35) / 0.45, 0.0, 1.0)
        canvas = Image.blend(bg1, bg2, float(blend)).convert("RGBA")
        # Thick billowing ghostly smoke puffs peaking at u=0.55
        smoke_alpha = math.sin(min(1.0, u) * math.pi)
        sm = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sm)
        for k in range(9):
            sx = int(200 + k * 115 + math.sin(local_t * 1.6 + k) * 45)
            sy = int(380 - u * 160 + math.cos(local_t * 1.3 + k) * 35)
            sr = int(145 + (k % 3) * 45)
            sd.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(195, 202, 192, int(210 * smoke_alpha)))
        canvas.alpha_composite(sm.filter(ImageFilter.GaussianBlur(radius=32)))

    elif stype == "shrine_door_entry":
        bg_im = cache["bgs"][shot.get("bg", "kalighat_ruin_shrine")]
        walker_sp = cache["chars"][shot.get("walker_id", "maya_back")]
        canvas = render_shrine_door_entry(bg_im, walker_sp, u, t_global)

    elif stype == "ik_run_scene":
        bg_im = cache["bgs"][shot.get("bg", "village_dirt_road_night")]
        bg_f = _render_bg_ken_burns(bg_im, u, zoom0=1.02, zoom1=1.10, pan_x0=0.2, pan_x1=0.8)
        canvas = bg_f.convert("RGBA")
        ch_cfg = shot["characters"][0]
        sp_u = cache["chars"][ch_cfg["id"]]
        cx = int(round(ch_cfg.get("x0", 240) + (ch_cfg.get("x1", 1040) - ch_cfg.get("x0", 240)) * u))
        gy = ch_cfg.get("ground_y", 690)
        canvas = render_ik_locomotion(canvas, sp_u, cx, gy, ch_cfg.get("height", 480), t_global,
                                      running=shot.get("running", True), facing_right=ch_cfg.get("facing_right", True))

    elif stype == "hut_door_entry":
        bg_im = cache["bgs"][shot.get("bg", "hut_door_closed_night")]
        walker_sp = cache["chars"][shot.get("walker_id", "kaka_back")]
        canvas = render_hut_door_entry(bg_im, walker_sp, u, t_global)

    elif stype == "driving_bike":
        speed_px = shot.get("scroll_speed", 460.0)
        if shot.get("brake", False):
            speed_px = speed_px * max(0.05, 1.0 - u * 0.92)
        canvas = _render_scrolling_road(local_t, speed_px)
        prop_name = shot.get("bike_prop", "bike_riders_chandanpur")
        bike = cache["props"][prop_name].copy()
        bf, br = cache["props"].get(f"{prop_name}_wf"), cache["props"].get(f"{prop_name}_wr")
        if bf is not None and br is not None:
            ang = local_t * (580.0 if not shot.get("brake", False) else 220.0 * max(0.1, 1.0 - u))
            bmeta = shot.get("wheel_meta", {"front": [141, 558, 92], "rear": [708, 558, 92]})
            fx, fy, fr = bmeta["front"]
            rx, ry, rr = bmeta["rear"]
            bike.alpha_composite(bf.rotate(ang, resample=Image.Resampling.BICUBIC), (fx - fr, fy - fr))
            bike.alpha_composite(br.rotate(ang, resample=Image.Resampling.BICUBIC), (rx - rr, ry - rr))

        bw_t = shot.get("bike_w", 620)
        bh_t = int(round(bike.height * (bw_t / bike.width)))
        bike_sp = bike.resize((bw_t, bh_t), Image.Resampling.LANCZOS)
        bob = int(round(math.sin(local_t * 15.0) * 2.5))
        bx, by = shot.get("bike_x", 760), shot.get("bike_y", 425) + bob
        bx0, by0 = bx - bw_t // 2, by - bh_t // 2
        hx, hy = bx0 + int(bw_t * 0.22), by0 + int(bh_t * 0.43)
        beam = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(beam)
        bd.polygon([(hx, hy - 14), (hx, hy + 18), (hx - 500, hy + 145), (hx - 520, hy + 10)], fill=(255, 224, 65, 145))
        bd.polygon([(hx, hy - 7), (hx, hy + 10), (hx - 390, hy + 105), (hx - 410, hy + 38)], fill=(255, 245, 155, 195))
        canvas.alpha_composite(beam.filter(ImageFilter.GaussianBlur(radius=9)))
        canvas.alpha_composite(bike_sp, (bx0, by0))

    else:
        bg_im = cache["bgs"][shot["bg"]]
        bg_f = _render_bg_ken_burns(
            bg_im, u_smooth,
            zoom0=shot.get("zoom0", 1.0), zoom1=shot.get("zoom1", 1.0),
            pan_x0=shot.get("pan_x0", 0.5), pan_x1=shot.get("pan_x1", 0.5),
            pan_y0=shot.get("pan_y0", 0.5), pan_y1=shot.get("pan_y1", 0.5),
        )
        if shot.get("living_dholak", False):
            canvas = animate_dholak_courtyard(bg_f, t_global)
        else:
            if shot.get("wind_sway", False):
                bg_f = _apply_wind_sway(bg_f, t_global, shot.get("wind_strength", 1.0))
            canvas = bg_f.convert("RGBA")

        if shot.get("mist_overlay", False):
            mist = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            md = ImageDraw.Draw(mist)
            for k in range(4):
                mx = int(((local_t * (55 + k*18) + k * 340) % (W + 460)) - 230)
                my = 360 + k * 65 + int(math.sin(local_t * 1.3 + k) * 14)
                md.ellipse([mx - 220, my - 45, mx + 220, my + 45], fill=(215, 232, 250, 48))
            canvas.alpha_composite(mist.filter(ImageFilter.GaussianBlur(radius=28)))

        if shot.get("parked_car_right"):
            car_sp = _render_car_with_wheels(0.0, target_w=760)
            px, py = shot.get("parked_car_x", 965), shot.get("parked_car_y", 385)
            canvas.alpha_composite(car_sp, (px, py))
            glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            gd = ImageDraw.Draw(glow)
            gx, gy = px + 36, py + int(car_sp.height * 0.48)
            gd.ellipse([gx - 110, gy - 85, gx + 110, gy + 85], fill=(255, 226, 65, 165))
            gd.ellipse([gx - 55, gy - 42, gx + 55, gy + 42], fill=(255, 248, 170, 215))
            canvas.alpha_composite(glow.filter(ImageFilter.GaussianBlur(radius=24)))

        cam_z = shot.get("zoom0", 1.0) + (shot.get("zoom1", 1.0) - shot.get("zoom0", 1.0)) * u_smooth
        z_ratio = cam_z / shot.get("zoom0", 1.0)
        for ch in shot.get("characters", []):
            ckey = ch["id"]
            viseme = "X"
            if ch.get("rhubarb"):
                viseme = _get_viseme(cache["rhubarb"].get(ch["rhubarb"], []), local_t)
            x0, x1 = ch["x"], ch.get("x1", ch["x"])
            by0, by1 = ch["bottom_y"], ch.get("bottom_y1", ch["bottom_y"])
            h0, h1 = ch["height"], ch.get("height1", ch["height"])
            cx_base = x0 + (x1 - x0) * u
            by_base = by0 + (by1 - by0) * u
            h_base = h0 + (h1 - h0) * u
            is_moving = (x1 != x0 or by1 != by0 or h1 != h0)
            is_walk_stride = ch.get("walk_stride", False) or (is_moving and ("back" in ckey))
            c_phase = ch.get("phase", 0.0)
            if is_walk_stride:
                bob_y = -int(round(abs(math.sin(t_global * 3.4 + c_phase)) * 5.0))
            else:
                bob_y = int(round(math.sin(t_global * 2.1 + c_phase) * 3.0))

            sp = _render_character(
                ckey, t_global, local_t,
                viseme=viseme,
                expression=ch.get("expression", "neutral"),
                mirror=ch.get("mirror", False),
                scale_h=h_base * z_ratio,
                night_tint=ch.get("night_tint", 0.92),
                walk_stride=is_walk_stride,
                phase=c_phase,
            )
            cx = int(round(W / 2 + (cx_base - W / 2) * z_ratio))
            by = int(round(H / 2 + (by_base - H / 2) * z_ratio)) + bob_y
            if is_walk_stride:
                sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                sw_sh = int(sp.width * 0.42)
                ImageDraw.Draw(sh).ellipse([cx - sw_sh, by - 14, cx + sw_sh, by + 10], fill=(0, 0, 0, 125))
                canvas.alpha_composite(sh.filter(ImageFilter.GaussianBlur(radius=6)))
            canvas.alpha_composite(sp, (cx - sp.width // 2, by - sp.height))

    if shot.get("storm_rain", False):
        canvas = _apply_storm_rain(canvas, frame_idx, t_global, shot.get("rain_intensity", 1.0))

    fade_in, fade_out = shot.get("fade_in", 0.0), shot.get("fade_out", 0.0)
    alpha_fade = 1.0
    if fade_in > 0 and local_t < fade_in:
        alpha_fade = min(alpha_fade, local_t / fade_in)
    if fade_out > 0 and (dur - local_t) < fade_out:
        alpha_fade = min(alpha_fade, max(0.0, (dur - local_t) / fade_out))

    rgb = canvas.convert("RGB")
    if alpha_fade < 0.999:
        rgb = Image.fromarray((np.array(rgb, dtype=np.float32) * alpha_fade).astype(np.uint8), "RGB")
    return frame_idx, rgb.tobytes()

def render_episode(manifest_path, dvt_dir, out_mp4, workers=None):
    with open(manifest_path) as f:
        ep = json.load(f)
    duration = float(ep["duration"])
    total_frames = int(round(duration * FPS))
    shots = ep["shots"]
    audio_path = ep["audio_path"]

    tasks = []
    for fi in range(total_frames):
        t = fi / FPS
        active = shots[-1]
        for s in shots:
            if s["start"] <= t < s["end"]:
                active = s
                break
        tasks.append((fi, t, active, dvt_dir))

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-", "-i", audio_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart", "-t", f"{duration:.3f}",
        out_mp4
    ]
    t_start = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    workers = workers or min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _, raw_bytes in ex.map(render_frame_task, tasks, chunksize=12):
            proc.stdin.write(raw_bytes)
    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {err.decode('utf-8', errors='ignore')[-500:]}")
    elapsed = time.time() - t_start
    print(f"Rendered {total_frames} frames -> {out_mp4} in {elapsed:.1f}s ({total_frames/elapsed:.1f} fps)")

if __name__ == "__main__":
    import sys
    render_episode(sys.argv[1], sys.argv[2], sys.argv[3])
