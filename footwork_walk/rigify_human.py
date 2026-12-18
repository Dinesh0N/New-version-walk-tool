# SPDX-License-Identifier: GPL-3.0-or-later
"""Dedicated Rigify Human Rig biomechanics walk generator and Rigify spawner."""

from __future__ import annotations

import math
from typing import Optional

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from . import compat, library_rigs, rig_analyzer, rust_backend


_HUMAN_PRESETS = {
    "AUTO": {
        "duty": 0.60,
        "stride_scale": 1.00,
        "lift_scale": 1.00,
        "bob": 0.028,
        "sway": 0.028,
        "lean_deg": 2.5,
        "hip_tilt_deg": 4.0,
        "hip_twist_deg": 6.5,
        "chest_twist_deg": 7.5,
        "arm_swing_deg": 19.0,
        "elbow_base_deg": 14.0,
        "elbow_dyn_deg": 12.0,
        "heel_strike_deg": 16.0,
        "heel_peel_deg": 24.0,
        "crouch_floor": 0.02,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "BIPED_WALK": {
        "duty": 0.60,
        "stride_scale": 1.00,
        "lift_scale": 1.00,
        "bob": 0.028,
        "sway": 0.028,
        "lean_deg": 2.5,
        "hip_tilt_deg": 4.0,
        "hip_twist_deg": 6.5,
        "chest_twist_deg": 7.5,
        "arm_swing_deg": 19.0,
        "elbow_base_deg": 14.0,
        "elbow_dyn_deg": 12.0,
        "heel_strike_deg": 16.0,
        "heel_peel_deg": 24.0,
        "crouch_floor": 0.02,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "BIPED_STROLL": {
        "duty": 0.65,
        "stride_scale": 0.84,
        "lift_scale": 0.72,
        "bob": 0.020,
        "sway": 0.026,
        "lean_deg": 0.8,
        "hip_tilt_deg": 3.0,
        "hip_twist_deg": 4.5,
        "chest_twist_deg": 5.0,
        "arm_swing_deg": 12.0,
        "elbow_base_deg": 10.0,
        "elbow_dyn_deg": 7.0,
        "heel_strike_deg": 11.0,
        "heel_peel_deg": 18.0,
        "crouch_floor": 0.015,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "HUMAN_STRUT": {
        "duty": 0.58,
        "stride_scale": 1.12,
        "lift_scale": 1.05,
        "bob": 0.032,
        "sway": 0.038,
        "lean_deg": 1.0,
        "hip_tilt_deg": 6.5,
        "hip_twist_deg": 9.0,
        "chest_twist_deg": 10.0,
        "arm_swing_deg": 25.0,
        "elbow_base_deg": 12.0,
        "elbow_dyn_deg": 14.0,
        "heel_strike_deg": 18.0,
        "heel_peel_deg": 28.0,
        "crouch_floor": 0.02,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "BIPED_MARCH": {
        "duty": 0.56,
        "stride_scale": 1.06,
        "lift_scale": 1.48,
        "bob": 0.030,
        "sway": 0.018,
        "lean_deg": 0.0,
        "hip_tilt_deg": 3.0,
        "hip_twist_deg": 5.0,
        "chest_twist_deg": 6.5,
        "arm_swing_deg": 32.0,
        "elbow_base_deg": 18.0,
        "elbow_dyn_deg": 16.0,
        "heel_strike_deg": 20.0,
        "heel_peel_deg": 26.0,
        "crouch_floor": 0.02,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "BIPED_LIMP": {
        "duty": 0.68,
        "stride_scale": 0.78,
        "lift_scale": 0.75,
        "bob": 0.036,
        "sway": 0.048,
        "lean_deg": 5.5,
        "hip_tilt_deg": 7.5,
        "hip_twist_deg": 5.5,
        "chest_twist_deg": 6.0,
        "arm_swing_deg": 14.0,
        "elbow_base_deg": 18.0,
        "elbow_dyn_deg": 9.0,
        "heel_strike_deg": 10.0,
        "heel_peel_deg": 16.0,
        "crouch_floor": 0.045,
        "r_phase": 0.38,
        "limp_hip_dip": 0.045,
    },
    "BIPED_TIRED": {
        "duty": 0.70,
        "stride_scale": 0.74,
        "lift_scale": 0.55,
        "bob": 0.018,
        "sway": 0.034,
        "lean_deg": 10.5,
        "hip_tilt_deg": 2.8,
        "hip_twist_deg": 4.0,
        "chest_twist_deg": 4.0,
        "arm_swing_deg": 9.0,
        "elbow_base_deg": 12.0,
        "elbow_dyn_deg": 6.0,
        "heel_strike_deg": 7.0,
        "heel_peel_deg": 14.0,
        "crouch_floor": 0.055,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "BIPED_RUN": {
        "duty": 0.36,
        "stride_scale": 1.38,
        "lift_scale": 1.75,
        "bob": 0.055,
        "sway": 0.018,
        "lean_deg": 11.0,
        "hip_tilt_deg": 4.5,
        "hip_twist_deg": 9.0,
        "chest_twist_deg": 11.5,
        "arm_swing_deg": 38.0,
        "elbow_base_deg": 68.0,
        "elbow_dyn_deg": 22.0,
        "heel_strike_deg": 12.0,
        "heel_peel_deg": 26.0,
        "crouch_floor": 0.06,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "BIPED_SPRINT": {
        "duty": 0.28,
        "stride_scale": 1.56,
        "lift_scale": 2.05,
        "bob": 0.064,
        "sway": 0.014,
        "lean_deg": 18.0,
        "hip_tilt_deg": 5.0,
        "hip_twist_deg": 11.0,
        "chest_twist_deg": 14.0,
        "arm_swing_deg": 48.0,
        "elbow_base_deg": 82.0,
        "elbow_dyn_deg": 26.0,
        "heel_strike_deg": 8.0,
        "heel_peel_deg": 30.0,
        "crouch_floor": 0.08,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "BIPED_SNEAK": {
        "duty": 0.72,
        "stride_scale": 0.85,
        "lift_scale": 0.75,
        "bob": 0.014,
        "sway": 0.036,
        "lean_deg": 14.0,
        "hip_tilt_deg": 2.5,
        "hip_twist_deg": 8.0,
        "chest_twist_deg": 7.0,
        "arm_swing_deg": 11.0,
        "elbow_base_deg": 28.0,
        "elbow_dyn_deg": 8.0,
        "heel_strike_deg": 8.0,
        "heel_peel_deg": 18.0,
        "crouch_floor": 0.14,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "BIPED_CATWALK": {
        "duty": 0.60,
        "stride_scale": 1.04,
        "lift_scale": 0.92,
        "bob": 0.022,
        "sway": 0.048,
        "lean_deg": -0.5,
        "hip_tilt_deg": 8.5,
        "hip_twist_deg": 11.0,
        "chest_twist_deg": 9.5,
        "arm_swing_deg": 15.0,
        "elbow_base_deg": 10.0,
        "elbow_dyn_deg": 8.0,
        "heel_strike_deg": 12.0,
        "heel_peel_deg": 28.0,
        "crouch_floor": 0.015,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
        "step_width_bias": -0.065,
    },
    "BIPED_SWAGGER": {
        "duty": 0.62,
        "stride_scale": 1.06,
        "lift_scale": 1.05,
        "bob": 0.044,
        "sway": 0.042,
        "lean_deg": -1.5,
        "hip_tilt_deg": 6.0,
        "hip_twist_deg": 9.5,
        "chest_twist_deg": 11.0,
        "arm_swing_deg": 27.0,
        "elbow_base_deg": 26.0,
        "elbow_dyn_deg": 16.0,
        "heel_strike_deg": 15.0,
        "heel_peel_deg": 22.0,
        "crouch_floor": 0.035,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
        "step_width_bias": 0.032,
        "arm_spread_bias": 5.5,
    },
    "BIPED_HEROIC": {
        "duty": 0.59,
        "stride_scale": 1.14,
        "lift_scale": 1.12,
        "bob": 0.026,
        "sway": 0.022,
        "lean_deg": -2.0,
        "hip_tilt_deg": 3.5,
        "hip_twist_deg": 6.0,
        "chest_twist_deg": 8.5,
        "arm_swing_deg": 22.0,
        "elbow_base_deg": 20.0,
        "elbow_dyn_deg": 12.0,
        "heel_strike_deg": 18.0,
        "heel_peel_deg": 26.0,
        "crouch_floor": 0.015,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
        "step_width_bias": 0.040,
        "arm_spread_bias": 6.5,
    },
    "BIPED_ELDERLY": {
        "duty": 0.76,
        "stride_scale": 0.62,
        "lift_scale": 0.42,
        "bob": 0.014,
        "sway": 0.032,
        "lean_deg": 13.0,
        "hip_tilt_deg": 2.5,
        "hip_twist_deg": 3.5,
        "chest_twist_deg": 3.5,
        "arm_swing_deg": 7.5,
        "elbow_base_deg": 22.0,
        "elbow_dyn_deg": 5.0,
        "heel_strike_deg": 5.0,
        "heel_peel_deg": 11.0,
        "crouch_floor": 0.06,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
        "step_width_bias": 0.025,
    },
    "BIPED_ZOMBIE": {
        "duty": 0.74,
        "stride_scale": 0.70,
        "lift_scale": 0.48,
        "bob": 0.032,
        "sway": 0.056,
        "lean_deg": 14.0,
        "hip_tilt_deg": 8.0,
        "hip_twist_deg": 8.5,
        "chest_twist_deg": 10.5,
        "arm_swing_deg": 10.0,
        "elbow_base_deg": 26.0,
        "elbow_dyn_deg": 6.0,
        "heel_strike_deg": 4.0,
        "heel_peel_deg": 10.0,
        "crouch_floor": 0.06,
        "r_phase": 0.34,
        "limp_hip_dip": 0.060,
        "zombie_arms": True,
        "head_tilt_deg": 16.0,
    },
    "BIPED_SKIP": {
        "duty": 0.42,
        "stride_scale": 1.18,
        "lift_scale": 1.75,
        "bob": 0.068,
        "sway": 0.026,
        "lean_deg": 4.0,
        "hip_tilt_deg": 5.5,
        "hip_twist_deg": 8.0,
        "chest_twist_deg": 9.5,
        "arm_swing_deg": 36.0,
        "elbow_base_deg": 32.0,
        "elbow_dyn_deg": 22.0,
        "heel_strike_deg": 14.0,
        "heel_peel_deg": 30.0,
        "crouch_floor": 0.03,
        "r_phase": 0.46,
        "limp_hip_dip": 0.0,
        "skip_hop": True,
    },
    "BIPED_JOG": {
        "duty": 0.44,
        "stride_scale": 1.22,
        "lift_scale": 1.42,
        "bob": 0.044,
        "sway": 0.020,
        "lean_deg": 7.5,
        "hip_tilt_deg": 4.0,
        "hip_twist_deg": 7.5,
        "chest_twist_deg": 9.5,
        "arm_swing_deg": 30.0,
        "elbow_base_deg": 52.0,
        "elbow_dyn_deg": 18.0,
        "heel_strike_deg": 14.0,
        "heel_peel_deg": 25.0,
        "crouch_floor": 0.045,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
    },
    "BIPED_CROUCH_WALK": {
        "duty": 0.68,
        "stride_scale": 0.80,
        "lift_scale": 0.72,
        "bob": 0.010,
        "sway": 0.026,
        "lean_deg": 18.0,
        "hip_tilt_deg": 2.5,
        "hip_twist_deg": 6.5,
        "chest_twist_deg": 5.5,
        "arm_swing_deg": 12.0,
        "elbow_base_deg": 58.0,
        "elbow_dyn_deg": 10.0,
        "heel_strike_deg": 8.0,
        "heel_peel_deg": 18.0,
        "crouch_floor": 0.19,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
        "step_width_bias": 0.035,
    },
    "BIPED_IDLE_BREATHE": {
        "duty": 1.00,
        "stride_scale": 0.0,
        "lift_scale": 0.0,
        "bob": 0.008,
        "sway": 0.016,
        "lean_deg": 0.5,
        "hip_tilt_deg": 1.8,
        "hip_twist_deg": 2.2,
        "chest_twist_deg": 2.0,
        "arm_swing_deg": 2.5,
        "elbow_base_deg": 12.0,
        "elbow_dyn_deg": 2.0,
        "heel_strike_deg": 0.0,
        "heel_peel_deg": 0.0,
        "crouch_floor": 0.01,
        "r_phase": 0.50,
        "limp_hip_dip": 0.0,
        "idle_mode": True,
    },
}


def _hermite_fwd(w: float, stride: float, duty: float) -> float:
    slope_ratio = min(0.6, (1.0 - duty) / max(duty, 0.2))
    m = -slope_ratio * stride
    w2 = w * w
    w3 = w2 * w
    h00 = 2.0 * w3 - 3.0 * w2 + 1.0
    h10 = w3 - 2.0 * w2 + w
    h01 = -2.0 * w3 + 3.0 * w2
    h11 = w3 - w2
    return h00 * (-0.5 * stride) + h10 * m + h01 * (0.5 * stride) + h11 * m


def _eval_human_foot_trajectory(
    u: float,
    duty: float,
    stride: float,
    step_height: float,
    heel_strike_rad: float,
    heel_peel_rad: float,
) -> tuple[float, float, float, float]:
    """Return ``(fwd_off, lift_z, heel_rocker_rx, toe_curl_rx)`` for phase ``u in [0, 1)``."""
    if u < duty:
        s = u / max(duty, 1e-5)
        fwd_off = (0.5 - s) * stride
        lift = 0.0
        if s < 0.18:
            t_hs = s / 0.18
            heel_rx = -heel_strike_rad * 0.5 * (1.0 + math.cos(math.pi * t_hs))
        elif s <= 0.62:
            heel_rx = 0.0
        else:
            t_peel = (s - 0.62) / 0.38
            heel_rx = heel_peel_rad * 0.5 * (1.0 - math.cos(math.pi * t_peel))
        toe_rx = 0.0
        return fwd_off, lift, heel_rx, toe_rx

    w = (u - duty) / max(1.0 - duty, 1e-5)
    fwd_off = _hermite_fwd(w, stride, duty)
    w_skew = w ** 0.85
    lift = step_height * (math.sin(math.pi * w_skew) ** 1.2)
    blend = 0.5 * (1.0 - math.cos(math.pi * w))
    heel_rx = heel_peel_rad * (1.0 - blend) + (-heel_strike_rad) * blend
    toe_rx = 0.18 * math.sin(math.pi * w) if w < 0.65 else 0.0
    return fwd_off, lift, heel_rx, toe_rx


def _axis_angle_mat3(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 Rodrigues rotation matrix around unit ``axis`` by ``angle`` rad."""
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def _rot_diff_mat3(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Shortest-arc 3x3 rotation matrix mapping unit ``v_from`` to unit ``v_to``."""
    d = float(np.clip(np.dot(v_from, v_to), -1.0, 1.0))
    if d > 0.999999:
        return np.eye(3, dtype=np.float64)
    if d < -0.999999:
        orth = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(v_from[0]) > 0.9:
            orth = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(v_from, orth)
        axis /= max(1e-12, float(np.linalg.norm(axis)))
        return _axis_angle_mat3(axis, math.pi)
    axis = np.cross(v_from, v_to)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    return _axis_angle_mat3(axis / norm, math.acos(d))


def _synthesize_rigify_cycle_fast_numpy(
    fwd_world_v: Vector,
    preset_params: dict,
    cycle_frames: int,
    stride: float,
    step_h: float,
    bob_amp: float,
    sway_amp: float,
    needed_crouch: float,
    lean_rad: float,
    hip_tilt_rad: float,
    hip_twist_rad: float,
    chest_twist_rad: float,
    arm_mode: str,
    arm_swing_mult: float,
    arm_spread_rad: float,
    arm_swing_rad: float,
    elbow_base_rad: float,
    elbow_dyn_rad: float,
    heel_strike_rad: float,
    heel_peel_rad: float,
    step_width_off: float,
    toe_out_rad: float,
    leg_len: float,
    arm_world_np: np.ndarray,
    neck_follow: float,
    head_follow: float,
    fk_limb_follow_l: float,
    fk_limb_follow_r: float,
    hik_follows_torso_l: bool,
    hik_follows_torso_r: bool,
    rest_w_22: np.ndarray,
    has_bone_22: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast analytical 22-bone Rigify synthesizer in NumPy (~1.5ms, zero depsgraph updates).

    Honors every real-time slider (bob, sway, lean, hip/chest twist, elbow bend, limp) across
    all 10 presets with identical bone-slot layout to Rust ``fw_synthesize_rigify_cycle``.
    """
    m = cycle_frames + 1
    basis_arr = np.broadcast_to(np.eye(4, dtype=np.float64), (22, m, 4, 4)).copy()
    tracked_w = np.empty((3, m, 4, 4), dtype=np.float64)

    fwd_w = np.array([fwd_world_v.x, fwd_world_v.y, 0.0], dtype=np.float64)
    fn = float(np.linalg.norm(fwd_w))
    if fn < 1e-8:
        fwd_w = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        fwd_w /= fn
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right_w = np.cross(fwd_w, up_w)
    right_w /= max(1e-12, float(np.linalg.norm(right_w)))
    left_w = -right_w

    duty = float(preset_params["duty"])
    r_phase = float(preset_params.get("r_phase", 0.50))
    limp_hip_dip = float(preset_params.get("limp_hip_dip", 0.0)) * (leg_len / 0.99)
    idle_mode = bool(preset_params.get("idle_mode", False))
    zombie_arms = bool(preset_params.get("zombie_arms", False))
    skip_hop = bool(preset_params.get("skip_hop", False))
    head_tilt_preset_rad = math.radians(float(preset_params.get("head_tilt_deg", 0.0)))
    arm_origin = arm_world_np[:3, 3]

    # Precompute inverse rest matrices for fast local basis conversion
    rest_inv = np.empty((22, 4, 4), dtype=np.float64)
    for i in range(22):
        rest_inv[i] = np.linalg.inv(rest_w_22[i]) if has_bone_22[i] else np.eye(4, dtype=np.float64)

    def _make_m4(pos: np.ndarray, rot3: np.ndarray) -> np.ndarray:
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = rot3
        out[:3, 3] = pos
        return out

    # Parent world transforms mirror Rigify Human hierarchy (root -> torso -> hips/chest -> neck -> head,
    # chest -> shoulder -> upper_arm_fk -> forearm_fk -> hand_fk, torso/root -> hand_ik).
    for k in range(m):
        t = float(k) / float(cycle_frames)
        w2pi = 2.0 * math.pi * t

        # 0: root (stays at rest in-place)
        tracked_w[0, k] = rest_w_22[0]

        # 1: torso
        t_delta = np.zeros(3, dtype=np.float64)
        torso_w = rest_w_22[1]
        if has_bone_22[1]:
            if idle_mode:
                bob_z = bob_amp * math.sin(w2pi)
                sway_x = sway_amp * math.sin(w2pi - 0.5)
            else:
                bob_z = -bob_amp * math.cos(2.0 * math.pi * (2.0 * (t - 0.10)))
                if skip_hop:
                    bob_z += 0.45 * bob_amp * max(0.0, math.sin(4.0 * math.pi * t))
                if limp_hip_dip > 1e-6:
                    bob_z -= limp_hip_dip * max(0.0, math.sin(w2pi))
                sway_x = sway_amp * math.sin(2.0 * math.pi * (t - 0.08))
            t_pos = (
                rest_w_22[1, :3, 3]
                + up_w * (-needed_crouch + bob_z)
                + left_w * sway_x
            )
            r_lean = _axis_angle_mat3(right_w, lean_rad)
            torso_w = _make_m4(t_pos, r_lean @ rest_w_22[1, :3, :3])
            basis_arr[1, k] = rest_inv[1] @ torso_w
            t_delta = t_pos - rest_w_22[1, :3, 3]
        torso_xform = torso_w @ rest_inv[1] if has_bone_22[1] else np.eye(4, dtype=np.float64)

        # 2: hips (child of torso)
        hips_yaw = -hip_twist_rad * math.cos(w2pi)
        hips_roll = hip_tilt_rad * math.sin(2.0 * math.pi * (t - 0.05))
        if has_bone_22[2]:
            h_pos = rest_w_22[2, :3, 3] + t_delta
            r_hips = _axis_angle_mat3(up_w, hips_yaw) @ _axis_angle_mat3(fwd_w, hips_roll)
            hips_w = _make_m4(h_pos, r_hips @ rest_w_22[2, :3, :3])
            hips_parent_rest = torso_xform @ rest_w_22[2]
            basis_arr[2, k] = np.linalg.inv(hips_parent_rest) @ hips_w

        # 3: chest (child of torso)
        chest_yaw = chest_twist_rad * math.cos(w2pi)
        chest_roll = -0.6 * hips_roll
        breath_pitch = -math.radians(2.8) * math.sin(w2pi) if idle_mode else 0.0
        chest_w = rest_w_22[3]
        if has_bone_22[3]:
            c_pos = rest_w_22[3, :3, 3] + t_delta + (up_w * (0.012 * math.sin(w2pi)) if idle_mode else 0.0)
            r_chest = (
                _axis_angle_mat3(up_w, chest_yaw)
                @ _axis_angle_mat3(fwd_w, chest_roll)
                @ _axis_angle_mat3(right_w, lean_rad * 0.4 + breath_pitch)
            )
            chest_w = _make_m4(c_pos, r_chest @ rest_w_22[3, :3, :3])
            chest_parent_rest = torso_xform @ rest_w_22[3]
            basis_arr[3, k] = np.linalg.inv(chest_parent_rest) @ chest_w
        chest_xform = chest_w @ rest_inv[3] if has_bone_22[3] else torso_xform

        # 4: neck
        neck_w = rest_w_22[4]
        if has_bone_22[4]:
            n_cur_pos = (chest_xform @ rest_w_22[4])[:3, 3]
            n_ref_rot = chest_xform[:3, :3] @ rest_w_22[4, :3, :3] if neck_follow > 0.5 else rest_w_22[4, :3, :3]
            n_ref_m = _make_m4(n_cur_pos, n_ref_rot)
            q_n = _axis_angle_mat3(up_w, -0.35 * chest_yaw) @ _axis_angle_mat3(right_w, -0.35 * lean_rad)
            neck_w = _make_m4(n_cur_pos, q_n @ n_ref_rot)
            basis_arr[4, k] = np.linalg.inv(n_ref_m) @ neck_w
        neck_xform = neck_w @ rest_inv[4] if has_bone_22[4] else chest_xform

        # 5: head
        if has_bone_22[5]:
            hd_cur_pos = (neck_xform @ rest_w_22[5])[:3, 3]
            hd_ref_rot = neck_xform[:3, :3] @ rest_w_22[5, :3, :3] if head_follow > 0.5 else rest_w_22[5, :3, :3]
            hd_ref_m = _make_m4(hd_cur_pos, hd_ref_rot)
            idle_look = math.radians(3.5) * math.sin(w2pi - 0.8) if idle_mode else 0.0
            q_hd = (
                _axis_angle_mat3(up_w, -0.55 * chest_yaw + idle_look)
                @ _axis_angle_mat3(fwd_w, head_tilt_preset_rad)
                @ _axis_angle_mat3(right_w, -0.85 * lean_rad)
            )
            head_w = _make_m4(hd_cur_pos, q_hd @ hd_ref_rot)
            basis_arr[5, k] = np.linalg.inv(hd_ref_m) @ head_w

        # 6,7: foot_ik.L / R; 8,9: heel; 10,11: toe
        for slot_f, slot_h, slot_t, phase, sx, tw_idx in (
            (6, 8, 10, 0.0, 1.0, 1),
            (7, 9, 11, r_phase, -1.0, 2),
        ):
            if idle_mode:
                fwd_off, lift_z, heel_rx, toe_rx = 0.0, 0.0, 0.0, 0.0
            else:
                u = (t + phase) % 1.0
                fwd_off, lift_z, heel_rx, toe_rx = _eval_human_foot_trajectory(
                    u, duty, stride, step_h, heel_strike_rad, heel_peel_rad
                )
                if skip_hop and u < duty:
                    # Secondary cheerful hop during stance push
                    s_st = u / max(duty, 1e-5)
                    if 0.45 < s_st < 0.85:
                        h_t = (s_st - 0.45) / 0.40
                        lift_z += 0.35 * step_h * math.sin(math.pi * h_t)
            f_pos = (
                rest_w_22[slot_f, :3, 3]
                + fwd_w * fwd_off
                + up_w * lift_z
                + left_w * (sx * step_width_off)
            )
            r_yaw = _axis_angle_mat3(up_w, sx * toe_out_rad)
            foot_w = _make_m4(f_pos, r_yaw @ rest_w_22[slot_f, :3, :3])
            tracked_w[tw_idx, k] = foot_w
            basis_arr[slot_f, k] = rest_inv[slot_f] @ foot_w

            if has_bone_22[slot_h]:
                ch, sh_ = math.cos(heel_rx), math.sin(heel_rx)
                basis_arr[slot_h, k] = np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, ch, -sh_, 0.0],
                        [0.0, sh_, ch, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
            if has_bone_22[slot_t]:
                ct, st = math.cos(-toe_rx), math.sin(-toe_rx)
                basis_arr[slot_t, k] = np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, ct, -st, 0.0],
                        [0.0, st, ct, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )

        # 12..19: FK Arms
        if arm_mode == "FK_SWING":
            for side_idx, (sh_s, ua_s, fa_s, ha_s, sign_opp, sx, fk_follow) in enumerate(
                (
                    (12, 14, 16, 18, -1.0, 1.0, fk_limb_follow_l),
                    (13, 15, 17, 19, 1.0, -1.0, fk_limb_follow_r),
                )
            ):
                if not (has_bone_22[ua_s] and has_bone_22[fa_s]):
                    continue
                sh_xform = chest_xform
                if has_bone_22[sh_s]:
                    sh_ref = chest_xform @ rest_w_22[sh_s]
                    sh_pitch = sign_opp * 0.12 * arm_swing_rad * math.cos(w2pi)
                    r_sh = _axis_angle_mat3(up_w, -sx * sh_pitch)
                    sh_w = _make_m4(sh_ref[:3, 3], r_sh @ sh_ref[:3, :3])
                    basis_arr[sh_s, k] = np.linalg.inv(sh_ref) @ sh_w
                    sh_xform = sh_w @ rest_inv[sh_s]

                ua_ref_pos = (sh_xform @ rest_w_22[ua_s])[:3, 3]
                ua_ref_rot = sh_xform[:3, :3] @ rest_w_22[ua_s, :3, :3] if fk_follow > 0.5 else rest_w_22[ua_s, :3, :3]
                ua_ref = _make_m4(ua_ref_pos, ua_ref_rot)

                cur_dir = ua_ref_rot[:, 1]
                cur_dir = cur_dir / max(1e-12, float(np.linalg.norm(cur_dir)))
                down_dir = up_w * (-math.cos(arm_spread_rad)) + left_w * (sx * math.sin(arm_spread_rad))
                down_dir /= max(1e-12, float(np.linalg.norm(down_dir)))
                r_down = _rot_diff_mat3(cur_dir, down_dir)

                swing_ang = sign_opp * arm_swing_rad * math.cos(2.0 * math.pi * (t - 0.04))
                if zombie_arms:
                    # Raised reaching zombie arms with subtle creepy bob
                    swing_ang = math.radians(72.0) + 0.45 * swing_ang + math.radians(4.0) * math.sin(w2pi + (0.0 if sx > 0 else 1.2))
                r_swing = _axis_angle_mat3(right_w, swing_ang)
                yaw_in = -sx * 0.15 * max(0.0, swing_ang)
                r_ua_tot = _axis_angle_mat3(up_w, yaw_in) @ r_swing @ r_down
                ua_w = _make_m4(ua_ref_pos, r_ua_tot @ ua_ref_rot)
                basis_arr[ua_s, k] = np.linalg.inv(ua_ref) @ ua_w
                ua_xform = ua_w @ rest_inv[ua_s]

                fa_ref = ua_xform @ rest_w_22[fa_s]
                ua_cur_dir = ua_w[:3, 1] / max(1e-12, float(np.linalg.norm(ua_w[:3, 1])))
                fa_cur_dir = fa_ref[:3, 1] / max(1e-12, float(np.linalg.norm(fa_ref[:3, 1])))
                rest_elbow = math.acos(float(np.clip(np.dot(ua_cur_dir, fa_cur_dir), -1.0, 1.0)))
                fwd_factor = 0.5 + 0.5 * sign_opp * math.cos(2.0 * math.pi * (t - 0.09))
                elbow_ang = elbow_base_rad + elbow_dyn_rad * fwd_factor
                extra_elbow = max(-0.25, elbow_ang - rest_elbow)
                fa_w = _make_m4(fa_ref[:3, 3], _axis_angle_mat3(right_w, extra_elbow) @ fa_ref[:3, :3])
                basis_arr[fa_s, k] = np.linalg.inv(fa_ref) @ fa_w
                fa_xform = fa_w @ rest_inv[fa_s]

                if has_bone_22[ha_s]:
                    ha_ref = fa_xform @ rest_w_22[ha_s]
                    wrist_follow = 0.08 * math.sin(2.0 * math.pi * (t - 0.12)) * sign_opp
                    ha_w = _make_m4(ha_ref[:3, 3], _axis_angle_mat3(right_w, wrist_follow) @ ha_ref[:3, :3])
                    basis_arr[ha_s, k] = np.linalg.inv(ha_ref) @ ha_w

        # 20, 21: IK Hands
        elif arm_mode == "IK_SWING":
            for hik_s, sign_opp, sx, fol_torso in (
                (20, -1.0, 1.0, hik_follows_torso_l),
                (21, 1.0, -1.0, hik_follows_torso_r),
            ):
                if not has_bone_22[hik_s]:
                    continue
                swing_y = sign_opp * 0.28 * arm_swing_mult * math.cos(2.0 * math.pi * (t - 0.04))
                arc_z = 0.05 * (swing_y / max(0.05, 0.28 * arm_swing_mult)) ** 2
                hip_side_w = (
                    arm_origin
                    + np.array([t_delta[0], t_delta[1], t_delta[2] * 0.5], dtype=np.float64)
                    + left_w * (0.24 * sx * (leg_len / 0.99))
                    + up_w * (0.94 * leg_len + arc_z)
                    + fwd_w * swing_y
                )
                r_hand = _axis_angle_mat3(right_w, 0.4 * sign_opp * arm_swing_rad * math.cos(w2pi))
                hik_w = _make_m4(hip_side_w, r_hand @ rest_w_22[hik_s, :3, :3])
                hik_parent_ref = (torso_xform @ rest_w_22[hik_s]) if fol_torso else rest_w_22[hik_s]
                basis_arr[hik_s, k] = np.linalg.inv(hik_parent_ref) @ hik_w

    return basis_arr, tracked_w


_RIGIFY_REST_CACHE: dict[tuple, dict] = {}


def clear_caches() -> None:
    """Clear cached Rigify rest-bone layout data."""
    _RIGIFY_REST_CACHE.clear()


def configure_rigify_limb_switches(
    arm_obj: bpy.types.Object,
    channelbag,
    frames: list[float],
    arm_mode: str = "FK_SWING",
    disable_ik_stretch: bool = True,
    write_fcurves: bool = True,
    return_specs: bool = False,
    action: Optional[bpy.types.Action] = None,
):
    """Set and key ``CONSTANT`` Rigify IK/FK, parent, and IK_Stretch custom properties."""
    written_keys: set[tuple[str, int]] = set()
    prop_specs: list[tuple[str, int, str, float]] = []
    if not frames:
        return (written_keys, prop_specs) if return_specs else written_keys

    sw_sig = f"{arm_mode}:{int(disable_ik_stretch)}"
    need_rig_set = action is None or action.get("_fw_rigify_sw_sig") != sw_sig
    if need_rig_set:
        library_rigs.ensure_rigify_props_overridable(arm_obj)

    pbs = arm_obj.pose.bones
    first_f = [frames[0], frames[-1]] if len(frames) > 1 else [frames[0]]

    def _safe_set_prop(pb, key: str, val) -> None:
        if not need_rig_set:
            return
        try:
            pb[key] = val
        except Exception:
            pass

    for side in ("L", "R"):
        tp = pbs.get(f"thigh_parent.{side}")
        if tp is not None:
            if "IK_FK" in tp:
                _safe_set_prop(tp, "IK_FK", 0.0)
                dp = compat.pose_bone_data_path(tp.name, '["IK_FK"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, tp.name, 0.0))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [0.0] * len(first_f),
                        group_name=tp.name, interpolation="CONSTANT",
                    )
            if "IK_parent" in tp:
                _safe_set_prop(tp, "IK_parent", 1)
                dp = compat.pose_bone_data_path(tp.name, '["IK_parent"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, tp.name, 1.0))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [1.0] * len(first_f),
                        group_name=tp.name, interpolation="CONSTANT",
                    )
            if disable_ik_stretch and "IK_Stretch" in tp:
                _safe_set_prop(tp, "IK_Stretch", 0.0)
                dp = compat.pose_bone_data_path(tp.name, '["IK_Stretch"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, tp.name, 0.0))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [0.0] * len(first_f),
                        group_name=tp.name, interpolation="CONSTANT",
                    )

        ap = pbs.get(f"upper_arm_parent.{side}")
        if ap is not None and arm_mode in ("FK_SWING", "IK_SWING"):
            ik_fk_val = 1.0 if arm_mode == "FK_SWING" else 0.0
            if "IK_FK" in ap:
                _safe_set_prop(ap, "IK_FK", ik_fk_val)
                dp = compat.pose_bone_data_path(ap.name, '["IK_FK"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, ap.name, ik_fk_val))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [ik_fk_val] * len(first_f),
                        group_name=ap.name, interpolation="CONSTANT",
                    )
            if arm_mode == "IK_SWING" and "IK_parent" in ap:
                _safe_set_prop(ap, "IK_parent", 2)
                dp = compat.pose_bone_data_path(ap.name, '["IK_parent"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, ap.name, 2.0))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [2.0] * len(first_f),
                        group_name=ap.name, interpolation="CONSTANT",
                    )

    if action is not None and need_rig_set:
        action["_fw_rigify_sw_sig"] = sw_sig

    if return_specs:
        return written_keys, prop_specs
    return written_keys


_RIGIFY_PRESET_ID = {
    "AUTO": 0,
    "BIPED_WALK": 1,
    "HUMAN_STRUT": 2,
    "BIPED_RUN": 3,
    "BIPED_SNEAK": 4,
}


def generate_rigify_human_walk_action(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    action_name: Optional[str] = None,
    assign_as_source: bool = True,
    prime_cache_name: Optional[str] = None,
    write_action_fcurves: bool = True,
) -> bpy.types.Action:
    """Generate a full-body anatomical walk cycle tailored to a Rigify Human Rig."""
    from . import footwork_solver, live_handlers

    pbs = arm_obj.pose.bones
    root_pb = pbs.get(setup.root_bone or "root") or pbs["root"]
    torso_pb = pbs.get("torso")
    hips_pb = pbs.get("hips")
    chest_pb = pbs.get("chest")
    neck_pb = pbs.get("neck")
    head_pb = pbs.get("head")

    foot_l = pbs.get("foot_ik.L")
    foot_r = pbs.get("foot_ik.R")
    if foot_l is None or foot_r is None:
        raise ValueError("Rigify foot_ik.L / foot_ik.R controls not found.")

    heel_l = pbs.get("foot_heel_ik.L")
    heel_r = pbs.get("foot_heel_ik.R")
    toe_l = pbs.get("toe_ik.L")
    toe_r = pbs.get("toe_ik.R")

    arm_mode = getattr(setup, "rigify_arm_mode", "FK_SWING")
    disable_stretch = bool(getattr(setup, "rigify_disable_ik_stretch", True))

    preset_name = setup.gait_preset if setup.gait_preset in _HUMAN_PRESETS else "BIPED_WALK"
    p = _HUMAN_PRESETS[preset_name]
    duty = p["duty"]

    arm_world = arm_obj.matrix_world.copy()
    fwd_arm = rig_analyzer.detect_forward_axis_armature(
        arm_obj, root_pb, [foot_l, foot_r], setup.forward_axis
    )
    fwd_world = arm_world.to_3x3() @ fwd_arm
    fwd_world.z = 0.0
    if fwd_world.length_squared < 1e-8:
        fwd_world = Vector((0.0, -1.0, 0.0))
    else:
        fwd_world.normalize()
    up_world = Vector((0.0, 0.0, 1.0))
    right_world = fwd_world.cross(up_world).normalized()
    left_world = -right_world

    mw_sig = tuple(round(arm_world[r][c], 5) for r in range(4) for c in range(4))
    rest_key = (arm_obj.name, len(arm_obj.data.bones), arm_mode, mw_sig)
    rest_cached = _RIGIFY_REST_CACHE.get(rest_key)
    if rest_cached is not None:
        leg_len = rest_cached["leg_len"]
        rest_leg_span = rest_cached["rest_leg_span"]
        slot_names = rest_cached["slot_names"]
        slot_pbs = [pbs.get(sn) if sn is not None else None for sn in slot_names]
        rest_w_22 = rest_cached["rest_w_22"]
        has_bone_22 = rest_cached["has_bone_22"]
        rot_modes_22 = rest_cached["rot_modes_22"]
    else:
        thigh_l = pbs.get("ORG-thigh.L") or pbs.get("thigh_fk.L") or pbs.get("thigh_ik.L")
        shin_l = pbs.get("ORG-shin.L") or pbs.get("shin_fk.L") or pbs.get("MCH-shin_ik.L")
        if thigh_l is not None and shin_l is not None:
            leg_len = (
                (arm_world @ thigh_l.bone.tail_local - arm_world @ thigh_l.bone.head_local).length
                + (arm_world @ shin_l.bone.tail_local - arm_world @ shin_l.bone.head_local).length
            )
            hip_z = (arm_world @ thigh_l.bone.head_local).z
            ankle_z = (arm_world @ foot_l.bone.head_local).z
            rest_leg_span = max(0.2, hip_z - ankle_z)
        else:
            leg_len = 0.99
            rest_leg_span = 0.985

        slot_pbs = [
            root_pb,
            torso_pb,
            hips_pb,
            chest_pb,
            neck_pb,
            head_pb,
            foot_l,
            foot_r,
            heel_l,
            heel_r,
            toe_l,
            toe_r,
            pbs.get("shoulder.L") if arm_mode == "FK_SWING" else None,
            pbs.get("shoulder.R") if arm_mode == "FK_SWING" else None,
            pbs.get("upper_arm_fk.L") if arm_mode == "FK_SWING" else None,
            pbs.get("upper_arm_fk.R") if arm_mode == "FK_SWING" else None,
            pbs.get("forearm_fk.L") if arm_mode == "FK_SWING" else None,
            pbs.get("forearm_fk.R") if arm_mode == "FK_SWING" else None,
            pbs.get("hand_fk.L") if arm_mode == "FK_SWING" else None,
            pbs.get("hand_fk.R") if arm_mode == "FK_SWING" else None,
            pbs.get("hand_ik.L") if arm_mode == "IK_SWING" else None,
            pbs.get("hand_ik.R") if arm_mode == "IK_SWING" else None,
        ]
        slot_names = [spb.name if spb is not None else None for spb in slot_pbs]
        rest_w_22 = np.zeros((22, 4, 4), dtype=np.float64)
        has_bone_22 = np.zeros(22, dtype=np.uint8)
        rot_modes_22 = np.full(22, 6, dtype=np.uint8)
        for s_i, spb in enumerate(slot_pbs):
            if spb is not None:
                has_bone_22[s_i] = 1
                rest_w_22[s_i] = np.array(arm_world @ spb.bone.matrix_local, dtype=np.float64)
                rot_modes_22[s_i] = rust_backend.ROT_MODE_TO_CODE.get(spb.rotation_mode, 6)
            else:
                rest_w_22[s_i] = np.eye(4, dtype=np.float64)

        if len(_RIGIFY_REST_CACHE) > 128:
            _RIGIFY_REST_CACHE.clear()
        _RIGIFY_REST_CACHE[rest_key] = {
            "leg_len": leg_len,
            "rest_leg_span": rest_leg_span,
            "slot_names": slot_names,
            "rest_w_22": rest_w_22,
            "has_bone_22": has_bone_22,
            "rot_modes_22": rot_modes_22,
        }

    user_stride = float(setup.stride_length)
    user_step_h = float(setup.step_height)
    user_bob = float(setup.hip_bob)
    user_sway = float(setup.hip_sway)

    stride = user_stride * p["stride_scale"]
    step_h = user_step_h * p["lift_scale"]

    # Proportional slider scaling so users can dial bob/sway all the way down to 0.0 on EVERY preset
    leg_ratio = leg_len / 0.99
    if preset_name in ("AUTO", "BIPED_WALK"):
        bob_amp = user_bob * leg_ratio
        sway_amp = user_sway * leg_ratio
    else:
        bob_amp = p["bob"] * leg_ratio * (user_bob / 0.03)
        sway_amp = p["sway"] * leg_ratio * (user_sway / 0.025)

    half_str = 0.5 * stride
    max_safe_vert = math.sqrt(max(0.05, (0.990 * leg_len) ** 2 - half_str ** 2))
    needed_crouch = min(
        0.18 * leg_len,
        max(float(p.get("crouch_floor", 0.02)) * leg_len, rest_leg_span - max_safe_vert),
    )

    user_lean_deg = float(getattr(setup, "torso_lean_deg", 2.5))
    eff_lean_deg = (
        user_lean_deg
        if preset_name in ("AUTO", "BIPED_WALK")
        else (p["lean_deg"] + (user_lean_deg - 2.5))
    )
    lean_rad = math.radians(eff_lean_deg)
    hip_tilt_rad = math.radians(p["hip_tilt_deg"])
    hip_twist_mult = float(getattr(setup, "hip_twist_amount", 1.0))
    chest_twist_mult = float(getattr(setup, "chest_twist_amount", 1.0))
    hip_twist_rad = math.radians(p["hip_twist_deg"]) * hip_twist_mult
    chest_twist_rad = math.radians(p["chest_twist_deg"]) * chest_twist_mult

    arm_swing_mult = float(getattr(setup, "arm_swing_amount", 1.0))
    arm_spread_deg = float(getattr(setup, "arm_spread_deg", 9.0)) + float(p.get("arm_spread_bias", 0.0))
    arm_spread_rad = math.radians(arm_spread_deg)
    arm_swing_rad = math.radians(p["arm_swing_deg"]) * arm_swing_mult
    user_elbow_deg = float(getattr(setup, "elbow_bend_deg", 15.0))
    eff_elbow_base_deg = max(0.0, p["elbow_base_deg"] + (user_elbow_deg - 15.0))
    elbow_base_rad = math.radians(eff_elbow_base_deg)
    elbow_dyn_rad = math.radians(p["elbow_dyn_deg"]) * arm_swing_mult

    roll_mult = float(getattr(setup, "foot_roll_amount", 1.0))
    heel_strike_rad = math.radians(p["heel_strike_deg"]) * roll_mult
    heel_peel_rad = math.radians(p["heel_peel_deg"]) * roll_mult

    step_width_off = float(getattr(setup, "step_width_offset", 0.0)) + float(p.get("step_width_bias", 0.0))
    toe_out_deg = float(getattr(setup, "toe_out_deg", 5.0))
    toe_out_rad = math.radians(toe_out_deg)

    action_name = action_name or f"FW_SrcWalk_{arm_obj.name}"
    action, _slot, bag = compat.ensure_object_action(
        arm_obj,
        action_name,
        clear_existing=False,
        use_fake_user=True,
        bind_to_object=bool(assign_as_source and getattr(setup, "path_object", None) is None),
    )

    cycle_frames = max(8, int(setup.cycle_frames))
    frames = [float(1 + k) for k in range(cycle_frames + 1)]

    prop_keys, prop_specs = configure_rigify_limb_switches(
        arm_obj,
        bag,
        frames,
        arm_mode=arm_mode,
        disable_ik_stretch=disable_stretch,
        write_fcurves=False,
        return_specs=True,
        action=action,
    )
    neck_follow = float(torso_pb.get("neck_follow", 0.5)) if torso_pb is not None else 0.5
    head_follow = float(torso_pb.get("head_follow", 0.0)) if torso_pb is not None else 0.0
    uap_l = pbs.get("upper_arm_parent.L")
    uap_r = pbs.get("upper_arm_parent.R")
    fk_l = float(uap_l.get("FK_limb_follow", 0.0)) if uap_l is not None else 0.0
    fk_r = float(uap_r.get("FK_limb_follow", 0.0)) if uap_r is not None else 0.0
    hik_t_l = (int(uap_l.get("IK_parent", 2)) == 2) if uap_l is not None else True
    hik_t_r = (int(uap_r.get("IK_parent", 2)) == 2) if uap_r is not None else True

    # Use ABI-200 Rust synthesizer when all active params match its exact C-ABI semantics;
    # otherwise use our 1.5ms pure-NumPy analytical synthesizer that supports all 10 presets
    # and full live slider authority (including lowering bob/sway to 0 and leaning Run/Sneak/Strut).
    can_use_rust_synth = (
        rust_backend.is_available()
        and preset_name in _RIGIFY_PRESET_ID
        and abs(hip_twist_mult - 1.0) < 1e-4
        and abs(chest_twist_mult - 1.0) < 1e-4
        and abs(user_elbow_deg - 15.0) < 1e-4
        and (preset_name in ("AUTO", "BIPED_WALK") or abs(user_lean_deg - 2.5) < 1e-4)
        and user_bob >= (p["bob"] * leg_ratio - 1e-4)
        and user_sway >= (p["sway"] * leg_ratio - 1e-4)
    )

    synth = None
    arm_world_np = np.array(arm_world, dtype=np.float64)
    if can_use_rust_synth:
        synth = rust_backend.synthesize_rigify_cycle_rust(
            arm_world=arm_world_np,
            fwd_world=np.array([fwd_world.x, fwd_world.y, fwd_world.z], dtype=np.float64),
            preset_id=_RIGIFY_PRESET_ID.get(preset_name, 1),
            cycle_frames=cycle_frames,
            user_stride=user_stride,
            user_step_h=user_step_h,
            user_bob=user_bob,
            user_sway=user_sway,
            arm_mode={"FK_SWING": 0, "IK_SWING": 1, "KEEP": 2}.get(arm_mode, 0),
            arm_swing_mult=arm_swing_mult,
            arm_spread_deg=arm_spread_deg,
            roll_mult=roll_mult,
            user_lean_deg=user_lean_deg,
            step_width_off=step_width_off,
            toe_out_deg=toe_out_deg,
            leg_len=leg_len,
            rest_leg_span=rest_leg_span,
            neck_follow=neck_follow,
            head_follow=head_follow,
            fk_limb_follow_l=fk_l,
            fk_limb_follow_r=fk_r,
            hik_follows_torso_l=hik_t_l,
            hik_follows_torso_r=hik_t_r,
            rest_world_22=rest_w_22,
            has_bone_22=has_bone_22,
            rot_modes_22=rot_modes_22,
        )

    if synth is None:
        synth = _synthesize_rigify_cycle_fast_numpy(
            fwd_world_v=fwd_world,
            preset_params=p,
            cycle_frames=cycle_frames,
            stride=stride,
            step_h=step_h,
            bob_amp=bob_amp,
            sway_amp=sway_amp,
            needed_crouch=needed_crouch,
            lean_rad=lean_rad,
            hip_tilt_rad=hip_tilt_rad,
            hip_twist_rad=hip_twist_rad,
            chest_twist_rad=chest_twist_rad,
            arm_mode=arm_mode,
            arm_swing_mult=arm_swing_mult,
            arm_spread_rad=arm_spread_rad,
            arm_swing_rad=arm_swing_rad,
            elbow_base_rad=elbow_base_rad,
            elbow_dyn_rad=elbow_dyn_rad,
            heel_strike_rad=heel_strike_rad,
            heel_peel_rad=heel_peel_rad,
            step_width_off=step_width_off,
            toe_out_rad=toe_out_rad,
            leg_len=leg_len,
            arm_world_np=arm_world_np,
            neck_follow=neck_follow,
            head_follow=head_follow,
            fk_limb_follow_l=fk_l,
            fk_limb_follow_r=fk_r,
            hik_follows_torso_l=hik_t_l,
            hik_follows_torso_r=hik_t_r,
            rest_w_22=rest_w_22,
            has_bone_22=has_bone_22,
        )

    basis_arr, tracked_w = synth
    frames_f32 = np.arange(1, cycle_frames + 2, dtype=np.float32)
    solved_tracked = {root_pb.name, foot_l.name, foot_r.name}
    do_write_bag = bool(
        write_action_fcurves
        or len(bag.fcurves) == 0
        or getattr(setup, "path_object", None) is None
    )
    quat_items, scalar_items = compat.batch_write_synthesized_bone_arrays(
        bag,
        slot_pbs,
        basis_arr,
        frames_f32,
        prop_specs,
        interpolation="LINEAR",
        skip_zero_location=True,
        solved_set=solved_tracked,
        write_to_bag=do_write_bag,
    )
    precomputed_unsolved = footwork_solver.build_unsolved_bundle_from_channels(
        quat_items, scalar_items, cycle_frames + 1
    )
    sampled_world_for_cache = {
        root_pb.name: [],
        foot_l.name: [],
        foot_r.name: [],
    }
    action["_fw_src_ver"] = int(action.get("_fw_src_ver", 0)) + 1
    action["_fw_fcurves_dirty"] = 0 if do_write_bag else 1
    if assign_as_source:
        live_handlers.push_suppress()
        try:
            setup.source_action = action
        finally:
            live_handlers.pop_suppress()
    footwork_solver.prime_cycle_cache_from_synthesis(
        scene=scene,
        arm_obj=arm_obj,
        setup=setup,
        source_action=action,
        sampled_world=sampled_world_for_cache,
        src_start=1,
        src_end=1 + cycle_frames,
        fwd_arm=fwd_arm,
        fwd_ref_world=fwd_world,
        cache_name=prime_cache_name,
        precomputed_unsolved=precomputed_unsolved,
        sampled_world_np=tracked_w,
    )
    return action


def _ensure_rigify_enabled() -> None:
    if "rigify" not in bpy.context.preferences.addons:
        bpy.ops.preferences.addon_enable(module="rigify")


def convert_metarig_to_rigify_human(
    context: bpy.types.Context,
    metarig_obj: bpy.types.Object,
) -> bpy.types.Object:
    """Generate a Rigify rig from ``metarig_obj``, remove the metarig, and select controls."""
    _ensure_rigify_enabled()
    if context.active_object is not None and context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    compat.safe_select_objects(context, metarig_obj, (metarig_obj,))

    bpy.ops.pose.rigify_generate()
    rig = context.active_object
    if rig is None or rig == metarig_obj:
        raise RuntimeError("Rigify generation did not produce a rig object.")

    metarig_data = metarig_obj.data
    bpy.data.objects.remove(metarig_obj, do_unlink=True)
    if metarig_data is not None and metarig_data.users == 0:
        bpy.data.armatures.remove(metarig_data)

    compat.safe_select_objects(context, rig, (rig,))
    bpy.ops.object.mode_set(mode="POSE")

    for pb in rig.pose.bones:
        pb.select = False
    for bname in ("foot_ik.L", "foot_ik.R", "root"):
        if bname in rig.pose.bones:
            rig.pose.bones[bname].select = True
    if "root" in rig.data.bones:
        rig.data.bones.active = rig.data.bones["root"]

    bpy.context.view_layer.update()
    return rig


def spawn_rigify_human_rig(context: bpy.types.Context) -> bpy.types.Object:
    """Add Blender's Rigify Human Metarig, generate the full rig, and select feet + root."""
    _ensure_rigify_enabled()
    if context.active_object is not None and context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    before_objs = set(bpy.data.objects)
    bpy.ops.object.armature_human_metarig_add()
    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    metarig = context.active_object or (new_objs[0] if new_objs else None)
    if metarig is None or metarig.type != "ARMATURE":
        raise RuntimeError("Failed to add Rigify Human Metarig.")

    return convert_metarig_to_rigify_human(context, metarig)
