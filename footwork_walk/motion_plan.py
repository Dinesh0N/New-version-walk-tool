# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-frame motion planning: speed ramps, pauses, gait blends, facing and turn-in-place."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import bpy

from . import compat
from .properties import facing_mode_to_degrees


@dataclass
class Corner:
    distance: float
    heading_in: float
    heading_out: float
    angle: float


@dataclass
class MotionPlan:
    dist: list[float]
    phase: list[float]  # continuous cycle phase in cycles (1.0 = one full cycle)
    stand_w: list[float]  # 0 = walking, 1 = fully settled standing pose
    stride_f: list[float]  # 1 = full stride, 0 = stepping in place
    facing: list[float]  # body yaw offset (rad, CCW) relative to travel direction
    heading: list[Optional[float]]  # absolute world heading override (rad) or None
    gait_w: list[list[float]]  # per-frame weights aligned with gait list
    dominant: list[int]
    corners: list[Corner] = field(default_factory=list)
    markers: list[dict] = field(default_factory=list)  # resolved event markers for overlay
    jump_events: list[dict] = field(default_factory=list)  # resolved JUMP path events


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _quintic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def sample_animated_setup_prop(
    scene: bpy.types.Scene,
    setup,
    prop_name: str,
    frames: list[int],
) -> Optional[list[float]]:
    """Evaluate a keyframed setup property (e.g. ``speed_scale``) per frame, or ``None``."""
    ad = scene.animation_data
    if ad is None or ad.action is None:
        return None
    try:
        data_path = f"{setup.path_from_id()}.{prop_name}"
    except Exception:
        return None
    slot = ad.action_slot
    if slot is None:
        slots = [s for s in ad.action.slots if s.target_id_type == "SCENE"]
        slot = slots[0] if slots else None
    bag = compat.get_channelbag(ad.action, slot)
    if bag is None:
        return None
    fc = bag.fcurves.find(data_path)
    if fc is None or len(fc.keyframe_points) == 0:
        return None
    return [float(fc.evaluate(float(f))) for f in frames]


def _heading_at(sampler, s: float) -> float:
    _pos, tan, _curv = sampler._eval_raw(s)
    return math.atan2(tan.y, tan.x)


def detect_corners(sampler, min_angle_deg: float, window: float = 0.5) -> list[Corner]:
    """Find sharp heading changes (> ``min_angle_deg`` within ``window`` metres) along the path."""
    L = sampler.total_length
    if L < max(1.0, 2.0 * window):
        return []
    step = 0.04
    half = 0.5 * window
    thresh = math.radians(min_angle_deg)
    s_vals = []
    s = half
    while s <= L - half:
        s_vals.append(s)
        s += step

    deltas = []
    for s in s_vals:
        d = _wrap_pi(_heading_at(sampler, s + half) - _heading_at(sampler, s - half))
        deltas.append(d)

    corners: list[Corner] = []
    i = 0
    n = len(s_vals)
    while i < n:
        if abs(deltas[i]) < thresh:
            i += 1
            continue
        j = i
        max_d = abs(deltas[i])
        while j + 1 < n and abs(deltas[j + 1]) >= thresh:
            j += 1
            if abs(deltas[j]) > max_d:
                max_d = abs(deltas[j])
        peak_ks = [k for k in range(i, j + 1) if abs(deltas[k]) >= 0.98 * max_d]
        s_c = sum(s_vals[k] for k in peak_ks) / float(len(peak_ks))
        if 0.3 <= s_c <= L - 0.3:
            h_in = _heading_at(sampler, max(0.0, s_c - window))
            h_out = _heading_at(sampler, min(L, s_c + window))
            ang = _wrap_pi(h_out - h_in)
            if abs(ang) >= thresh * 0.9:
                if not corners or s_c - corners[-1].distance > 2.0 * window:
                    corners.append(Corner(s_c, h_in, h_out, ang))
        i = j + 1
    return corners


def _blend_scalar(d: float, base: float, evs: list[tuple[float, float, float]]) -> float:
    v = base
    for d_e, val, b in evs:
        a = _smoothstep((d - (d_e - 0.5 * b)) / max(1e-6, b))
        if a > 0.0:
            v = v * (1.0 - a) + val * a
    return v


def _blend_gait(d: float, n_g: int, evs: list[tuple[float, int, float]]) -> list[float]:
    w = [0.0] * n_g
    w[0] = 1.0
    for d_e, g_idx, b in evs:
        a = _smoothstep((d - (d_e - 0.5 * b)) / max(1e-6, b))
        if a > 0.0:
            w = [x * (1.0 - a) for x in w]
            w[g_idx] += a
    return w


def build_motion_plan(
    scene: bpy.types.Scene,
    setup,
    sampler,
    gait_list: list,
    frames: list[int],
    fps: float,
    stop_at_end: bool,
) -> MotionPlan:
    """Simulate the character's travel along ``sampler`` and return a per-frame plan."""
    from . import gait_library

    n = len(frames)
    dt = 1.0 / fps
    L = sampler.total_length
    primary = gait_list[0][1]
    n_g = len(gait_list)
    key_to_idx = {key: i for i, (key, _a) in enumerate(gait_list)}

    speed_scale_base = max(0.05, float(setup.speed_scale))
    stride_scale_live = max(0.4, min(2.0, float(getattr(setup, "stride_scale_live", 1.0))))
    adaptive_slope_speed = max(0.0, min(1.0, float(getattr(setup, "adaptive_slope_speed", 0.0))))
    speed_anim = sample_animated_setup_prop(scene, setup, "speed_scale", frames)
    speed_vals = [max(0.05, v) for v in speed_anim] if speed_anim else [speed_scale_base] * n

    base_facing_deg = facing_mode_to_degrees(setup.facing_mode, setup.facing_angle)
    facing_anim = None
    if setup.facing_mode == "CUSTOM":
        facing_anim = sample_animated_setup_prop(scene, setup, "facing_angle", frames)

    start_offset = max(0.0, float(setup.start_offset))
    settle_len = max(0, int(setup.settle_frames))

    # Resolve path events
    pauses: list[tuple[float, int]] = []
    speed_evs: list[tuple[float, float, float]] = []
    gait_evs: list[tuple[float, int, float]] = []
    facing_evs: list[tuple[float, float, float]] = []
    jump_evs: list[dict] = []
    markers: list[dict] = []
    for ev in setup.path_events:
        if not ev.enabled:
            continue
        d_e = float(ev.path_factor) * L
        markers.append({"type": ev.event_type, "distance": d_e})
        if ev.event_type == "PAUSE":
            pauses.append((d_e, int(ev.pause_frames)))
        elif ev.event_type == "SPEED":
            speed_evs.append((d_e, float(ev.speed_multiplier), float(ev.blend_distance)))
        elif ev.event_type == "GAIT":
            key = gait_library.gait_key_for_event(ev)
            if key in key_to_idx:
                gait_evs.append((d_e, key_to_idx[key], float(ev.blend_distance)))
        elif ev.event_type == "FACING":
            deg = facing_mode_to_degrees(ev.facing_mode, ev.facing_angle)
            facing_evs.append((d_e, deg, float(ev.blend_distance)))
        elif ev.event_type == "JUMP":
            jh = max(0.05, float(getattr(ev, "jump_height", 0.75)))
            jd = max(0.15, float(getattr(ev, "jump_distance", 1.6)))
            markers[-1]["jump_height"] = jh
            markers[-1]["jump_distance"] = jd
            jump_evs.append(
                {
                    "distance": d_e,
                    "height": jh,
                    "span": jd,
                    "anticipation": max(0, int(getattr(ev, "jump_anticipation_frames", 6))),
                    "landing": max(0, int(getattr(ev, "jump_landing_frames", 8))),
                    "tuck": max(0.0, float(getattr(ev, "jump_tuck", 0.45))),
                }
            )
    for lst in (speed_evs, gait_evs, facing_evs):
        lst.sort(key=lambda e: e[0])
    jump_evs.sort(key=lambda e: e["distance"])

    plan = MotionPlan(
        dist=[0.0] * n,
        phase=[0.0] * n,
        stand_w=[0.0] * n,
        stride_f=[1.0] * n,
        facing=[0.0] * n,
        heading=[None] * n,
        gait_w=[[1.0] + [0.0] * (n_g - 1) for _ in range(n)],
        dominant=[0] * n,
        markers=markers,
        jump_events=jump_evs,
    )

    def facing_at(i: int, d: float) -> float:
        base = facing_anim[i] if facing_anim is not None else base_facing_deg
        return math.radians(_blend_scalar(d, base, facing_evs))

    # ------------------------------------------------------------------ FIT RANGE
    if setup.timing_mode == "FIT_RANGE":
        travel_span = max(0.0, L - start_offset)
        total_dur = max(dt, float(n - 1) * dt)
        fit_speed = travel_span / total_dur
        cycle_rate = fit_speed / max(0.05, primary.avg_speed)
        cur_d = start_offset
        phi = float(setup.phase_offset)
        for i in range(n):
            plan.dist[i] = cur_d
            plan.phase[i] = phi
            plan.facing[i] = facing_at(i, cur_d)
            cur_d += fit_speed * dt
            phi += cycle_rate * dt * primary.fps / float(primary.period)
        return plan

    # ------------------------------------------------------------------ STRIDE MATCH
    corners: list[Corner] = []
    if setup.turn_in_place:
        corners = detect_corners(sampler, float(setup.turn_in_place_angle))
    plan.corners = corners

    stops: list[dict] = []
    for d_p, hold in pauses:
        if d_p > start_offset + 1e-4 and (sampler.cyclic or d_p < L - 1e-4):
            stops.append({"d": d_p, "kind": "PAUSE", "hold": hold})
    for c in corners:
        if c.distance > start_offset + 0.05:
            turn_frames = int(
                math.ceil(abs(c.angle) / math.radians(max(10.0, setup.turn_in_place_speed)) * fps)
            )
            turn_frames = max(turn_frames, int(round(0.6 * primary.period)))
            stops.append({"d": c.distance, "kind": "TURN", "hold": turn_frames, "corner": c})
    end_d: Optional[float] = None
    if stop_at_end:
        end_d = max(start_offset, L - max(0.0, float(setup.end_offset)))
        stops = [s for s in stops if s["d"] < end_d - 1e-4]
        stops.append({"d": end_d, "kind": "END", "hold": 10 ** 9})
    stops.sort(key=lambda s: s["d"])

    brake_user = max(0.0, float(setup.brake_distance))
    lookahead = float(setup.turn_smoothing) * max(primary.wheelbase, 0.4)
    corner_zone = 0.5 * lookahead + 0.1

    ease_in = max(0, int(setup.ease_in_frames))
    delay = max(0, int(setup.start_delay_frames))
    resume_len = max(ease_in, settle_len, 6)

    cur_d = start_offset
    phi = float(setup.phase_offset)
    stop_ptr = 0
    if delay > 0:
        state = "DELAY"
    elif ease_in > 0:
        state = "RAMP"
    else:
        state = "WALK"
    counter = 0
    ramp_len = ease_in if ease_in > 0 else resume_len
    ramp_stand0 = 1.0
    ramp_from_turn = False
    hold_stop: Optional[dict] = None
    hold_stand = 0.0
    entry_stand = 0.0
    turn_heading: Optional[float] = None
    finished_corners: set[int] = set()

    for i in range(n):
        d_now = cur_d
        plan.dist[i] = d_now
        plan.phase[i] = phi
        w = _blend_gait(d_now, n_g, gait_evs) if gait_evs else plan.gait_w[i]
        plan.gait_w[i] = w
        plan.dominant[i] = max(range(n_g), key=lambda k: w[k])
        plan.facing[i] = facing_at(i, d_now)
        spd = speed_vals[i] * (_blend_scalar(d_now, 1.0, speed_evs) if speed_evs else 1.0)
        if adaptive_slope_speed > 1e-4:
            _p_s, tan3_s, _c_s = sampler._eval_raw(d_now)
            slope_z = max(-0.7, min(0.7, float(tan3_s.z)))
            slope_mult = max(0.45, min(1.35, 1.0 - adaptive_slope_speed * 0.72 * slope_z))
            spd *= slope_mult

        # Corner heading override zones (crisp pivot instead of lookahead pre-turn)
        for c_idx, c in enumerate(corners):
            if c.distance - corner_zone <= d_now < c.distance - 1e-6 and c_idx not in finished_corners:
                plan.heading[i] = c.heading_in
            elif c.distance - 1e-6 <= d_now <= c.distance + corner_zone:
                if c_idx in finished_corners:
                    plan.heading[i] = c.heading_out
                else:
                    plan.heading[i] = c.heading_in

        k_state = 1.0
        stand = 0.0
        stride = 1.0
        advance_phase = True
        move = True

        if state == "DELAY":
            stand = 1.0
            k_state = 0.0
            advance_phase = False
            move = False
            counter += 1
            if counter >= delay:
                state, counter, ramp_len, ramp_stand0 = "RAMP", 0, (ease_in or resume_len), 1.0
                ramp_from_turn = False
        elif state == "RAMP":
            a = _quintic(counter / float(max(1, ramp_len)))
            stand = ramp_stand0 * (1.0 - a)
            k_state = max(a, 0.02)
            stride = a if ramp_from_turn else 1.0
            counter += 1
            if counter > ramp_len:
                state = "WALK"
        elif state == "HOLD":
            if hold_stop is not None and hold_stop["kind"] == "PAUSE":
                eff_settle = min(settle_len, max(1, hold_stop["hold"] // 2))
            else:
                eff_settle = settle_len
            a_hold = _quintic(counter / float(eff_settle)) if eff_settle > 0 else 1.0
            hold_stand = entry_stand + (1.0 - entry_stand) * a_hold
            stand = hold_stand
            k_state = 0.0
            advance_phase = False
            move = False
            counter += 1
            if hold_stop is not None and hold_stop["kind"] == "PAUSE" and counter >= hold_stop["hold"]:
                state, counter, ramp_len, ramp_stand0 = "RAMP", 0, resume_len, hold_stand
                ramp_from_turn = False
        elif state == "TURN":
            c = hold_stop["corner"]
            a = _quintic(counter / float(max(1, hold_stop["hold"])))
            turn_heading = c.heading_in + c.angle * a
            plan.heading[i] = turn_heading
            stride = 0.0
            k_state = 0.0
            move = False
            counter += 1
            if counter >= hold_stop["hold"]:
                finished_corners.add(corners.index(c))
                turn_heading = c.heading_out
                state, counter, ramp_len, ramp_stand0 = "RAMP", 0, resume_len, 0.0
                ramp_from_turn = True

        # Braking toward the next stop
        k_brake = 1.0
        next_stop = stops[stop_ptr] if stop_ptr < len(stops) else None
        if move and next_stop is not None:
            brake = brake_user
            if next_stop["kind"] == "TURN":
                brake = max(brake, 0.45)
            r = next_stop["d"] - d_now
            if brake > 1e-4 and r < brake:
                k_brake = max(0.12, math.sqrt(max(0.0, r) / brake))
                if next_stop["kind"] == "TURN":
                    stride = min(stride, k_brake)

        plan.stand_w[i] = stand
        plan.stride_f[i] = stride

        # Advance to the next frame
        phi_now = phi
        cadence_k = math.sqrt(max(0.0, k_state * k_brake))
        inv_period = sum(
            w[g] * gait_list[g][1].fps / float(gait_list[g][1].period) for g in range(n_g)
        )
        if state == "TURN":
            phi += speed_vals[i] * inv_period * dt
        elif advance_phase:
            phi += spd * cadence_k * inv_period * dt

        if move:
            v_inst = 0.0
            for g in range(n_g):
                if w[g] > 1e-5:
                    ana = gait_list[g][1]
                    u = (phi_now * ana.period) % float(ana.period)
                    i0 = int(math.floor(u))
                    i1 = min(ana.period, i0 + 1)
                    fr = u - i0
                    v_inst += w[g] * (ana.v_char[i0] * (1.0 - fr) + ana.v_char[i1] * fr)
            v_world = max(0.01, v_inst * stride_scale_live * spd) * k_state * k_brake
            new_d = cur_d + v_world * dt
            if next_stop is not None and new_d >= next_stop["d"]:
                new_d = next_stop["d"]
                stop_ptr += 1
                hold_stop = next_stop
                entry_stand = stand
                counter = 0
                if next_stop["kind"] == "TURN":
                    state = "TURN"
                else:
                    state = "HOLD"
            cur_d = new_d

    return plan


# ---------------------------------------------------------------------------
# v2.3.0 Pure-Math Motion Realism & Viewport Heatmap Kernels
# ---------------------------------------------------------------------------


def collect_jump_events(setup, path_len: float) -> list[dict]:
    """Extract enabled JUMP path events from ``setup`` in ascending distance order."""
    out: list[dict] = []
    if setup is None or path_len <= 1e-6:
        return out
    for ev in getattr(setup, "path_events", ()):
        if not getattr(ev, "enabled", True):
            continue
        if getattr(ev, "event_type", "") != "JUMP":
            continue
        out.append(
            {
                "distance": max(0.0, min(path_len, float(ev.path_factor) * path_len)),
                "height": max(0.05, float(getattr(ev, "jump_height", 0.75))),
                "span": max(0.15, float(getattr(ev, "jump_distance", 1.6))),
                "anticipation": max(0, int(getattr(ev, "jump_anticipation_frames", 6))),
                "landing": max(0, int(getattr(ev, "jump_landing_frames", 8))),
                "tuck": max(0.0, float(getattr(ev, "jump_tuck", 0.45))),
            }
        )
    out.sort(key=lambda e: e["distance"])
    return out


def compute_jump_profile(
    dists,
    path_len: float,
    jump_events: list[dict],
    fps: float = 24.0,
) -> dict:
    """Compute per-frame ballistic jump arc, takeoff crouch, mid-air tuck & landing squash.

    Guarantees ``foot_dz == 0.0`` during anticipation crouch and landing recovery so planted
    feet never slide on takeoff or touchdown.
    """
    n = len(dists)
    pelvis_dz = [0.0] * n
    foot_dz = [0.0] * n
    airborne = [0.0] * n
    pitch = [0.0] * n
    resolved: list[dict] = []

    if n < 2 or not jump_events:
        return {
            "pelvis_dz": pelvis_dz,
            "foot_dz": foot_dz,
            "airborne": airborne,
            "pitch": pitch,
            "events_resolved": resolved,
        }

    fps_f = max(1.0, float(fps))
    d_list = [float(d) for d in dists]

    for jev in jump_events:
        d_start = float(jev.get("distance", 0.0))
        height = max(0.05, float(jev.get("height", 0.75)))
        span = max(0.15, float(jev.get("span", 1.6)))
        ant_f = max(0, int(jev.get("anticipation", 6)))
        land_f = max(0, int(jev.get("landing", 8)))
        tuck = max(0.0, float(jev.get("tuck", 0.45)))

        # Locate takeoff frame (first frame reaching d_start)
        f_takeoff = -1
        for i in range(n):
            if d_list[i] >= d_start - 1e-4:
                f_takeoff = i
                break
        if f_takeoff < 0 or f_takeoff >= n - 1:
            continue

        # Locate landing frame (first frame reaching d_start + span)
        d_end = d_start + span
        f_land = -1
        for i in range(f_takeoff + 1, n):
            if d_list[i] >= d_end - 1e-4:
                f_land = i
                break
        if f_land < 0:
            # Estimate flight duration from ballistic kinematics t = sqrt(8h/g)
            est_sec = max(0.28, math.sqrt(8.0 * height / 9.81))
            f_land = min(n - 1, f_takeoff + max(4, int(round(est_sec * fps_f))))
        if f_land <= f_takeoff + 1:
            f_land = min(n - 1, f_takeoff + 4)
        if f_land <= f_takeoff:
            continue

        crouch_depth = min(0.24, 0.22 * height)
        land_depth = min(0.28, 0.26 * height)
        tuck_lift = min(0.42, 0.45 * height) * tuck

        # 1. Takeoff anticipation crouch (feet stay 100% grounded: foot_dz += 0.0)
        if ant_f > 0:
            a0 = max(0, f_takeoff - ant_f)
            denom = float(max(1, f_takeoff - a0))
            for i in range(a0, f_takeoff):
                u = float(i - a0) / denom
                s = math.sin(math.pi * u)
                crouch_w = s * s
                pelvis_dz[i] -= crouch_depth * crouch_w
                pitch[i] += 0.16 * crouch_w

        # 2. Ballistic airborne parabola [f_takeoff .. f_land]
        air_len = float(max(1, f_land - f_takeoff))
        for i in range(f_takeoff, f_land + 1):
            u = float(i - f_takeoff) / air_len
            parab = 4.0 * height * u * (1.0 - u)
            sin_u = math.sin(math.pi * u)
            pelvis_dz[i] += parab
            # Tuck legs smoothly near apex; strictly 0.0 at takeoff (u=0) and landing (u=1)
            foot_dz[i] += parab + tuck_lift * (sin_u * sin_u)
            if sin_u > airborne[i]:
                airborne[i] = sin_u
            # Launch tilt up, apex level, landing reach forward
            pitch[i] += -0.18 * math.sin(2.0 * math.pi * u)

        # 3. Landing compression & damped recovery (feet stay 100% grounded: foot_dz += 0.0)
        if land_f > 0 and f_land < n - 1:
            l1 = min(n - 1, f_land + land_f)
            denom = float(max(1, l1 - f_land))
            for i in range(f_land + 1, l1 + 1):
                u = float(i - f_land) / denom
                damp = math.sin(math.pi * u) * math.exp(-2.0 * u)
                pelvis_dz[i] -= land_depth * damp
                pitch[i] += 0.20 * damp

        resolved.append(
            {
                "f_takeoff": f_takeoff,
                "f_land": f_land,
                "f_apex": (f_takeoff + f_land) // 2,
                "distance": d_start,
                "d_end": min(path_len, d_end),
                "height": height,
            }
        )

    return {
        "pelvis_dz": pelvis_dz,
        "foot_dz": foot_dz,
        "airborne": airborne,
        "pitch": pitch,
        "events_resolved": resolved,
    }


def _delay_signal(vals: list[float], delay_frames: float) -> list[float]:
    """Fractional-frame causal delay of a 1D signal (holds initial sample before t=0)."""
    n = len(vals)
    if n == 0 or delay_frames <= 1e-4:
        return list(vals)
    out = [0.0] * n
    for i in range(n):
        src = float(i) - delay_frames
        if src <= 0.0:
            out[i] = vals[0]
        elif src >= float(n - 1):
            out[i] = vals[-1]
        else:
            i0 = int(math.floor(src))
            fr = src - float(i0)
            out[i] = vals[i0] * (1.0 - fr) + vals[i0 + 1] * fr
    return out


def compute_secondary_overlap_spring(
    dists,
    headings,
    pelvis_dz=None,
    fps: float = 24.0,
    strength: float = 0.65,
    damping: float = 0.45,
    stiffness: float = 2.2,
    delay_frames: float = 2.0,
) -> dict:
    """Compute physically damped spring-inertia secondary motion (pitch/roll/yaw) per body tier.

    Reacts to forward start/stop acceleration, turn angular velocity, and vertical jump impulses.
    Pure-Python math (< 0.3 ms for 240 frames) for deterministic live performance and offline tests.
    """
    n = len(dists)
    zeros = [0.0] * n
    empty = {
        tier: {"pitch": list(zeros), "roll": list(zeros), "yaw": list(zeros)}
        for tier in ("spine", "neck", "head", "arms", "prop")
    }
    if n < 3 or strength <= 1e-5:
        return empty

    dt = 1.0 / max(1.0, float(fps))
    d = [float(x) for x in dists]
    h = [float(x) for x in headings]
    pz = [float(x) for x in pelvis_dz] if pelvis_dz is not None and len(pelvis_dz) == n else zeros

    # Compute smooth velocity, forward acceleration, yaw rate, and vertical acceleration
    vel = [0.0] * n
    omega = [0.0] * n
    vz = [0.0] * n
    for i in range(1, n):
        vel[i] = (d[i] - d[i - 1]) / dt
        omega[i] = _wrap_pi(h[i] - h[i - 1]) / dt
        vz[i] = (pz[i] - pz[i - 1]) / dt
    vel[0] = vel[1]
    omega[0] = omega[1]
    vz[0] = vz[1]

    # Target spring excitations (radians)
    tgt_pitch = [0.0] * n
    tgt_roll = [0.0] * n
    tgt_yaw = [0.0] * n
    for i in range(1, n):
        a_fwd = max(-12.0, min(12.0, (vel[i] - vel[i - 1]) / dt))
        a_z = max(-16.0, min(16.0, (vz[i] - vz[i - 1]) / dt))
        w_turn = max(-5.0, min(5.0, omega[i]))
        w_acc = max(-12.0, min(12.0, (omega[i] - omega[i - 1]) / dt))
        # Accelerating forward -> upper body lags slightly back (-pitch); braking -> nods forward (+pitch)
        # Landing deceleration (a_z > 0 upward impulse) -> nods forward (+pitch)
        tgt_pitch[i] = max(-0.42, min(0.42, (-0.032 * a_fwd + 0.018 * a_z) * strength))
        # Centrifugal lean outward/lag during turns
        tgt_roll[i] = max(-0.38, min(0.38, (-0.085 * w_turn) * strength))
        # Rotational inertia yaw lag on sharp turn onset/exit
        tgt_yaw[i] = max(-0.42, min(0.42, (-0.025 * w_acc) * strength))

    # Sub-stepped semi-implicit Euler second-order damped spring (unconditionally stable)
    omega_n = max(1.0, float(stiffness) * 3.8)
    zeta = max(0.12, min(1.5, float(damping) * 1.15))
    substeps = 4
    h_dt = dt / float(substeps)

    def _sim_spring(target: list[float]) -> list[float]:
        x = 0.0
        v = 0.0
        out = [0.0] * n
        for i in range(n):
            t_val = target[i]
            for _ in range(substeps):
                acc = (omega_n * omega_n) * (t_val - x) - (2.0 * zeta * omega_n) * v
                v += acc * h_dt
                x += v * h_dt
            out[i] = max(-0.55, min(0.55, x))
        return out

    sp_pitch = _sim_spring(tgt_pitch)
    sp_roll = _sim_spring(tgt_roll)
    sp_yaw = _sim_spring(tgt_yaw)

    tiers = (
        ("spine", 0.45, 0.55),
        ("neck", 0.90, 0.72),
        ("head", 1.35, 1.00),
        ("arms", 1.15, 0.85),
        ("prop", 1.85, 1.45),
    )
    res: dict = {}
    d_base = max(0.0, float(delay_frames))
    for name, lag_mul, amp_mul in tiers:
        lag = d_base * lag_mul
        res[name] = {
            "pitch": [v * amp_mul for v in _delay_signal(sp_pitch, lag)],
            "roll": [v * amp_mul for v in _delay_signal(sp_roll, lag)],
            "yaw": [v * amp_mul for v in _delay_signal(sp_yaw, lag)],
        }
    return res


def compute_transition_envelopes(
    dists,
    headings,
    fps: float = 24.0,
    start_frames: int = 14,
    stop_frames: int = 16,
    pivot_angle_deg: float = 55.0,
) -> dict:
    """Compute smooth Start, Stop, and Pivot-Turn transition envelopes from path travel."""
    n = len(dists)
    start_w = [0.0] * n
    stop_w = [0.0] * n
    pivot_w = [0.0] * n
    pivot_sign = [0.0] * n
    if n < 3:
        return {
            "start_w": start_w,
            "stop_w": stop_w,
            "pivot_w": pivot_w,
            "pivot_sign": pivot_sign,
        }

    d = [float(x) for x in dists]
    h = [float(x) for x in headings]
    dt = 1.0 / max(1.0, float(fps))

    # Find first frame where character actually starts moving
    f_move0 = 0
    for i in range(1, n):
        if abs(d[i] - d[i - 1]) > 1e-4:
            f_move0 = max(0, i - 1)
            break

    # Find last frame where character is still moving
    f_move1 = n - 1
    for i in range(n - 1, 0, -1):
        if abs(d[i] - d[i - 1]) > 1e-4:
            f_move1 = i
            break

    # Start transition bell (peaks mid-launch, settles cleanly to 0)
    sf = max(2, int(start_frames))
    for i in range(f_move0, min(n, f_move0 + sf)):
        u = float(i - f_move0) / float(sf)
        start_w[i] = math.sin(math.pi * u)

    # Stop transition bell (ramps in as character brakes to stop)
    ef = max(2, int(stop_frames))
    stop_begin = max(f_move0 + 1, f_move1 - ef)
    stop_end = min(n - 1, f_move1 + max(2, ef // 3))
    span_stop = float(max(1, stop_end - stop_begin))
    for i in range(stop_begin, stop_end + 1):
        u = float(i - stop_begin) / span_stop
        stop_w[i] = math.sin(math.pi * u)

    # Pivot-turn detection from heading angular rate
    thresh_rad_s = math.radians(max(20.0, float(pivot_angle_deg)))
    for i in range(1, n - 1):
        # Measure heading change over a ~0.35s window
        w_half = max(1, int(round(0.18 * fps)))
        i0 = max(0, i - w_half)
        i1 = min(n - 1, i + w_half)
        dh = _wrap_pi(h[i1] - h[i0])
        rate = abs(dh) / max(dt, float(i1 - i0) * dt)
        if rate > thresh_rad_s * 0.5:
            mag = min(1.0, (rate - thresh_rad_s * 0.5) / max(0.35, thresh_rad_s))
            pivot_w[i] = mag
            pivot_sign[i] = 1.0 if dh >= 0.0 else -1.0

    # Light temporal smoothing on pivot envelope
    for _ in range(2):
        pw = list(pivot_w)
        ps = list(pivot_sign)
        for i in range(1, n - 1):
            pw[i] = 0.25 * pivot_w[i - 1] + 0.5 * pivot_w[i] + 0.25 * pivot_w[i + 1]
            ps[i] = 0.25 * pivot_sign[i - 1] + 0.5 * pivot_sign[i] + 0.25 * pivot_sign[i + 1]
        pivot_w = pw
        pivot_sign = ps

    return {
        "start_w": start_w,
        "stop_w": stop_w,
        "pivot_w": pivot_w,
        "pivot_sign": pivot_sign,
    }


def _heatmap_color_ramp(t: float, palette: str = "SPEED") -> tuple[float, float, float, float]:
    """Map normalized scalar ``t`` in [0, 1] to RGBA color for viewport heatmaps."""
    t = max(0.0, min(1.0, float(t)))
    if palette == "SLOPE":
        # Green (flat) -> Yellow (moderate) -> Red (steep)
        if t < 0.5:
            u = t * 2.0
            return (0.15 + 0.85 * u, 0.90, 0.25 * (1.0 - u), 0.92)
        u = (t - 0.5) * 2.0
        return (1.0, 0.90 * (1.0 - u) + 0.15 * u, 0.10, 0.95)
    if palette == "CURVATURE":
        # Cyan (straight) -> Amber (turn) -> Magenta (sharp corner)
        if t < 0.5:
            u = t * 2.0
            return (0.15 + 0.85 * u, 0.88 - 0.20 * u, 0.95 * (1.0 - u) + 0.10 * u, 0.92)
        u = (t - 0.5) * 2.0
        return (1.0, 0.68 * (1.0 - u) + 0.12 * u, 0.10 + 0.85 * u, 0.95)
    # SPEED: Deep Blue (pause/slow) -> Cyan -> Green -> Yellow -> Orange/Red (sprint)
    if t < 0.33:
        u = t / 0.33
        return (0.12, 0.35 + 0.55 * u, 0.95, 0.92)
    if t < 0.66:
        u = (t - 0.33) / 0.33
        return (0.12 + 0.83 * u, 0.90, 0.95 * (1.0 - u) + 0.15 * u, 0.92)
    u = (t - 0.66) / 0.34
    return (0.95 + 0.05 * u, 0.90 * (1.0 - u) + 0.22 * u, 0.15 * (1.0 - u), 0.95)


def compute_path_heatmap_samples(
    points: list[tuple[float, float, float]],
    speeds: list[float],
    slopes: list[float],
    curvatures: list[float],
    mode: str = "SPEED",
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float, float]]]:
    """Build line-strip vertices and RGBA colors for Speed, Slope, or Curvature heatmap."""
    n = len(points)
    if n < 2 or mode == "OFF":
        return [], []

    if mode == "SLOPE":
        raw = [min(1.0, abs(float(s)) / 0.45) for s in slopes[:n]]
    elif mode == "CURVATURE":
        raw = [min(1.0, abs(float(c)) / 1.4) for c in curvatures[:n]]
    else:
        max_spd = max([abs(float(s)) for s in speeds[:n]] + [1.2])
        min_spd = min([abs(float(s)) for s in speeds[:n]] + [0.0])
        span = max(0.35, max_spd - min_spd)
        raw = [(abs(float(s)) - min_spd) / span for s in speeds[:n]]

    out_pts: list[tuple[float, float, float]] = []
    out_cols: list[tuple[float, float, float, float]] = []
    for i in range(n):
        p = points[i]
        out_pts.append((float(p[0]), float(p[1]), float(p[2]) + 0.025))
        out_cols.append(_heatmap_color_ramp(raw[i], palette=mode))
    return out_pts, out_cols

