"""2-bone analytical 2D Inverse Kinematics (IK) solver for arms and legs."""

from __future__ import annotations

import math
from typing import Tuple


def solve_two_bone_ik(
    root: Tuple[float, float],
    target: Tuple[float, float],
    len1: float,
    len2: float,
    bend_dir: int = 1,
) -> Tuple[float, float, Tuple[float, float], Tuple[float, float]]:
    """Solve 2-bone 2D IK using the law of cosines.

    Parameters
    ----------
    root : (x, y)
        World or rig-local position of the shoulder/hip joint.
    target : (x, y)
        Desired position of the wrist/ankle end-effector.
    len1 : float
        Length of upper bone (upper arm / thigh) in pixels.
    len2 : float
        Length of lower bone (forearm / shin) in pixels.
    bend_dir : int
        +1 or -1 controlling elbow/knee bend direction.

    Returns
    -------
    angle1_deg : float
        Angle of upper bone in degrees (0 deg = pointing straight down +Y,
        positive = clockwise in screen space or counter-clockwise depending on PIL rotate).
        Specifically returns standard atan2 angle in degrees relative to +Y downward axis:
        angle = degrees(atan2(dx, dy)) so 0 deg is straight down.
    angle2_deg : float
        Angle of lower bone in degrees relative to +Y downward axis.
    mid_joint : (x, y)
        Solved elbow/knee coordinates.
    end_pos : (x, y)
        Achieved wrist/ankle coordinates (clamped to max reach if target is too far).
    """
    rx, ry = root
    tx, ty = target
    dx = tx - rx
    dy = ty - ry
    dist = math.hypot(dx, dy)

    min_reach = max(1e-3, abs(len1 - len2) + 1e-3)
    max_reach = max(min_reach + 1e-3, (len1 + len2) - 1e-3)

    if dist < 1e-5:
        dx, dy, dist = 0.0, min_reach, min_reach
    elif dist > max_reach:
        scale = max_reach / dist
        dx *= scale
        dy *= scale
        dist = max_reach
    elif dist < min_reach:
        scale = min_reach / dist
        dx *= scale
        dy *= scale
        dist = min_reach

    # Base angle from root to target in standard math coords (atan2(dy, dx))
    base_angle = math.atan2(dy, dx)

    # Law of cosines for shoulder offset
    cos_a = (len1 * len1 + dist * dist - len2 * len2) / (2.0 * len1 * dist)
    cos_a = max(-1.0, min(1.0, cos_a))
    angle_a = math.acos(cos_a)

    theta1 = base_angle + (1 if bend_dir >= 0 else -1) * angle_a
    mx = rx + len1 * math.cos(theta1)
    my = ry + len1 * math.sin(theta1)

    ex = rx + dx
    ey = ry + dy
    theta2 = math.atan2(ey - my, ex - mx)

    # Convert to degrees relative to straight-down (+Y axis, which is +pi/2 in screen coords)
    # PIL Image.rotate(deg) rotates counter-clockwise!
    # A limb drawn pointing straight down (+Y) rotated by +deg CCW moves its tip to (+sin(deg), +cos(deg)).
    # Wait: in screen coords (+X right, +Y down):
    # Rotating (0, L) CCW by alpha gives (L*sin(alpha), L*cos(alpha))!
    # Let's verify: (x', y') for CCW rotation in screen coords (Y down) is actually:
    # PIL rotates mathematically CCW on the image grid (where top-left is 0,0), so a vector pointing down (0, +1)
    # rotated by +90 deg CCW points RIGHT (+1, 0).
    # Therefore, vector (vx, vy) corresponds to PIL CCW angle = atan2(vx, vy)!
    ang1_deg = math.degrees(math.atan2(mx - rx, my - ry))
    ang2_deg = math.degrees(math.atan2(ex - mx, ey - my))
    return ang1_deg, ang2_deg, (mx, my), (ex, ey)


def compute_walk_cycle_targets(
    hip_near: Tuple[float, float],
    hip_far: Tuple[float, float],
    leg_len: float,
    phase: float,
    stride_x: float = 55.0,
    lift_y: float = 28.0,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Generate procedural 2D walk cycle foot targets for near and far legs."""
    def foot(hip: Tuple[float, float], p: float) -> Tuple[float, float]:
        fx = hip[0] + math.sin(p) * stride_x
        fy = hip[1] + leg_len - max(0.0, math.cos(p)) * lift_y
        return (fx, fy)

    return foot(hip_near, phase), foot(hip_far, phase + math.pi)
