# SPDX-License-Identifier: GPL-3.0-or-later
"""Live curve-edit dependency handlers and Vulkan-safe 3D Viewport GPU overlay."""

from __future__ import annotations

from typing import Optional

import bpy
from bpy.app.handlers import persistent
from mathutils import Vector

from . import compat, curve_sampler, footwork_solver


_IS_SOLVING: bool = False
_SUPPRESS_DEPTH: int = 0
_CURVE_SIGS: dict[str, tuple] = {}
_GROUND_SIGS: dict[str, tuple] = {}
_TARGET_SIGS: dict[str, tuple] = {}
_PENDING_QUEUE: list[tuple[str, str]] = []  # (scene_name, arm_name)
_CROWD_PENDING_QUEUE: list[tuple[str, str, bool]] = []  # (scene_name, arm_name, regen_gait)
_REGEN_GAIT_QUEUE: set[tuple[str, str]] = set()
_TIMER_REGISTERED: bool = False
_CROWD_TIMER_REGISTERED: bool = False
_DRAW_HANDLE = None
_OVERLAY_BATCH_CACHE: dict[tuple, list[tuple[tuple, object]]] = {}
_HEATMAP_BATCH_CACHE: dict[tuple, object] = {}
_TRAJ_BATCH_CACHE: dict[tuple, dict] = {}

_MARKER_COLORS = {
    "PAUSE": (1.0, 0.32, 0.32, 0.9),
    "SPEED": (1.0, 0.82, 0.2, 0.9),
    "GAIT": (0.25, 0.95, 0.45, 0.9),
    "FACING": (0.75, 0.4, 1.0, 0.9),
    "TURN": (0.2, 0.9, 1.0, 0.9),
    "JUMP": (0.12, 0.96, 0.92, 0.95),
}

_CROWD_SYNC_GAIT_ATTRS = (
    "gait_preset",
    "cycle_frames",
    "stride_length",
    "step_height",
    "hip_bob",
    "hip_sway",
    "hip_twist_amount",
    "chest_twist_amount",
    "elbow_bend_deg",
    "rigify_arm_mode",
    "rigify_disable_ik_stretch",
    "arm_swing_amount",
    "arm_spread_deg",
    "foot_roll_amount",
    "torso_lean_deg",
    "step_width_offset",
    "toe_out_deg",
)

_CROWD_SYNC_LIVE_ATTRS = (
    "speed_scale",
    "ground_mode",
    "ground_level",
    "ground_object",
    "stair_mode",
    "step_clearance",
    "body_height_smoothing",
    "adaptive_slope_speed",
    "slope_lean_amount",
    "terrain_foot_conform",
    "step_impact_weight",
    "prevent_foot_collision",
    "min_foot_separation",
    "turn_smoothing",
    "bank_into_turns",
    "bank_amount",
    "align_slope_pitch",
    "facing_mode",
    "facing_angle",
    "look_at_target",
    "look_at_influence",
    "look_at_max_angle",
    "look_at_pitch",
    "foot_z_offset",
    "hip_height_offset",
    "stride_scale_live",
    "step_height_scale_live",
    "gait_asymmetry",
    "organic_noise",
    "treadmill_preview",
    "realtime_preview_mode",
    "preview_window_radius",
    "use_nla_layer",
    "acting_action",
    "hip_bob_scale_live",
    "hip_sway_scale_live",
    "spine_pitch_offset_deg",
    "spine_roll_offset_deg",
    "spine_yaw_offset_deg",
    "head_pitch_offset_deg",
    "head_yaw_offset_deg",
    "head_tilt_offset_deg",
    "head_stabilize",
    "shoulder_shrug_deg",
    "arm_swing_scale_live",
    "wrist_relax_deg",
    "breathing_amount",
    "knee_out_offset",
    "foot_roll_scale_live",
    "foot_pitch_offset_deg",
    "keyframe_mode",
    "keyframe_interpolation",
    "keyframe_handle_type",
    "smart_contact_handles",
    "clean_preserve_extrema",
    "keyframe_clean_tolerance",
    "keyframe_pose_step",
    "enable_secondary_overlap",
    "overlap_strength",
    "overlap_damping",
    "overlap_stiffness",
    "overlap_delay_frames",
    "overlap_prop_bone",
    "enable_smart_transitions",
    "transition_start_frames",
    "transition_stop_frames",
    "pivot_turn_anticipation",
    "start_transition_action",
    "stop_transition_action",
    "pivot_turn_action",
    "upper_body_overlay",
    "upper_body_overlay_blend",
    "upper_body_overlay_action",
    "upper_body_wave_speed",
)


def push_suppress() -> None:
    global _SUPPRESS_DEPTH
    _SUPPRESS_DEPTH += 1


def pop_suppress() -> None:
    global _SUPPRESS_DEPTH
    if _SUPPRESS_DEPTH > 0:
        _SUPPRESS_DEPTH -= 1


def is_solving() -> bool:
    return bool(_IS_SOLVING or _SUPPRESS_DEPTH > 0)


def invalidate_overlay_cache(arm_name: Optional[str] = None) -> None:
    """Clear cached GPU overlay, heatmap, and trajectory batches when solve results change."""
    if arm_name is None:
        _OVERLAY_BATCH_CACHE.clear()
        _HEATMAP_BATCH_CACHE.clear()
        _TRAJ_BATCH_CACHE.clear()
        return
    for cache in (_OVERLAY_BATCH_CACHE, _HEATMAP_BATCH_CACHE, _TRAJ_BATCH_CACHE):
        for k in list(cache.keys()):
            if k[0] == arm_name:
                cache.pop(k, None)


def tag_view3d_redraw() -> None:
    """Request redraw on all open 3D Viewports."""
    wm = getattr(bpy.context, "window_manager", None)
    if wm is not None:
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()


def _compute_target_signature(target_obj: Optional[bpy.types.Object]) -> tuple:
    """Signature for look-at target that stays constant during normal playback scrubbing."""
    if target_obj is None:
        return ()
    ad = target_obj.animation_data
    if ad is not None and ad.action is not None:
        slot = compat.find_object_slot(ad.action, target_obj)
        return ("ANIM", footwork_solver._source_action_signature(ad.action, slot))
    mw = target_obj.matrix_world
    return ("MAT", tuple(round(mw[r][c], 5) for r in range(4) for c in range(4)))


def _compute_ground_signature(ground_obj: Optional[bpy.types.Object]) -> tuple:
    if ground_obj is None:
        return ()
    mw = ground_obj.matrix_world
    mw_sig = tuple(round(mw[r][c], 5) for r in range(4) for c in range(4))
    mesh = getattr(ground_obj, "data", None)
    nv = len(mesh.vertices) if mesh is not None and hasattr(mesh, "vertices") else 0
    np_ = len(mesh.polygons) if mesh is not None and hasattr(mesh, "polygons") else 0
    return (mw_sig, nv, np_)


def record_setup_signatures(setup) -> None:
    """Snapshot curve, ground & target signatures after a solve so we don't re-trigger."""
    if setup.path_object is not None:
        _CURVE_SIGS[setup.path_object.name] = curve_sampler.compute_curve_signature(
            setup.path_object
        )
    if setup.ground_object is not None:
        _GROUND_SIGS[setup.ground_object.name] = _compute_ground_signature(
            setup.ground_object
        )
    target_obj = getattr(setup, "look_at_target", None)
    if target_obj is not None:
        _TARGET_SIGS[target_obj.name] = _compute_target_signature(target_obj)


def _maybe_regen_procedural_source(scene: bpy.types.Scene, setup) -> None:
    """Regenerate procedural/Rigify walk source cycle if editable and managed by FootWork."""
    arm_obj = setup.armature_object
    if arm_obj is None:
        return
    src_act = setup.source_action
    can_regen = src_act is None or (
        getattr(src_act, "library", None) is None
        and src_act.name.startswith("FW_SrcWalk_")
    )
    if not can_regen:
        return

    from . import gait_library, procedural_gait

    gait_library.invalidate_rig_variants(arm_obj)
    target_act_name = src_act.name if src_act is not None else None
    procedural_gait.generate_procedural_walk_action(
        scene,
        arm_obj,
        setup,
        action_name=target_act_name,
        assign_as_source=True,
        write_action_fcurves=False,
    )


def _timer_flush_crowd_pending():
    """Flush staggered crowd sibling solves in interactive viewport mode."""
    global _CROWD_TIMER_REGISTERED
    _CROWD_TIMER_REGISTERED = False
    if not _CROWD_PENDING_QUEUE:
        return None

    # Solve up to 2 crowd siblings per 16ms tick to keep interactive slider drags silky smooth
    batch = _CROWD_PENDING_QUEUE[:2]
    del _CROWD_PENDING_QUEUE[:2]

    for scene_name, arm_name, do_regen in batch:
        scene = bpy.data.scenes.get(scene_name)
        if scene is None:
            continue
        state = getattr(scene, "footwork_state", None)
        if state is None:
            continue
        for sib in state.setups:
            if (
                sib.armature_object is not None
                and sib.armature_object.name == arm_name
                and sib.live_update
                and sib.path_object is not None
            ):
                _solve_under_lock(scene, sib, regen_gait=do_regen, propagate_crowd=False)
                break

    tag_view3d_redraw()
    if _CROWD_PENDING_QUEUE:
        _CROWD_TIMER_REGISTERED = True
        return 0.016
    return None


def _schedule_crowd_sibling(scene_name: str, arm_name: str, regen_gait: bool) -> None:
    global _CROWD_TIMER_REGISTERED
    for idx, (s_name, a_name, old_regen) in enumerate(_CROWD_PENDING_QUEUE):
        if s_name == scene_name and a_name == arm_name:
            _CROWD_PENDING_QUEUE[idx] = (s_name, a_name, bool(old_regen or regen_gait))
            break
    else:
        _CROWD_PENDING_QUEUE.append((scene_name, arm_name, bool(regen_gait)))
    if not _CROWD_TIMER_REGISTERED:
        _CROWD_TIMER_REGISTERED = True
        bpy.app.timers.register(_timer_flush_crowd_pending, first_interval=0.012)


def _solve_under_lock(
    scene: bpy.types.Scene,
    setup,
    regen_gait: bool = False,
    propagate_crowd: bool = True,
) -> None:
    global _IS_SOLVING
    if _IS_SOLVING:
        return
    _IS_SOLVING = True
    push_suppress()
    try:
        record_setup_signatures(setup)
        if regen_gait:
            _maybe_regen_procedural_source(scene, setup)
        if setup.source_action is not None and setup.path_object is not None:
            footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=False)
            if setup.armature_object is not None:
                invalidate_overlay_cache(setup.armature_object.name)
        record_setup_signatures(setup)

        if propagate_crowd and getattr(setup, "sync_crowd_live", True) and setup.crowd_group:
            state = getattr(scene, "footwork_state", None)
            if state is not None:
                siblings = [
                    sib
                    for sib in state.setups
                    if sib != setup
                    and sib.crowd_group == setup.crowd_group
                    and sib.live_update
                    and sib.armature_object is not None
                    and sib.path_object is not None
                ]
                defer_siblings = (not bpy.app.background) and len(siblings) > 1
                for sib in siblings:
                    for attr in _CROWD_SYNC_LIVE_ATTRS:
                        try:
                            setattr(sib, attr, getattr(setup, attr))
                        except Exception:
                            pass
                    if regen_gait:
                        for attr in _CROWD_SYNC_GAIT_ATTRS:
                            try:
                                setattr(sib, attr, getattr(setup, attr))
                            except Exception:
                                pass
                    if defer_siblings:
                        _schedule_crowd_sibling(scene.name, sib.armature_object.name, regen_gait)
                    else:
                        if regen_gait:
                            _maybe_regen_procedural_source(scene, sib)
                        if sib.source_action is not None:
                            footwork_solver.solve_walk_on_path(scene, sib, force_reanalyze=False)
                            invalidate_overlay_cache(sib.armature_object.name)
                            record_setup_signatures(sib)
    except Exception as exc:
        setup.status_message = f"Solve error: {exc}"
    finally:
        pop_suppress()
        _IS_SOLVING = False


def _timer_flush_pending():
    global _TIMER_REGISTERED
    _TIMER_REGISTERED = False
    items = list(_PENDING_QUEUE)
    _PENDING_QUEUE.clear()
    regen_items = set(_REGEN_GAIT_QUEUE)
    _REGEN_GAIT_QUEUE.clear()

    seen: set[tuple[str, str]] = set()
    for scene_name, arm_name in items:
        if (scene_name, arm_name) in seen:
            continue
        seen.add((scene_name, arm_name))
        scene = bpy.data.scenes.get(scene_name)
        if scene is None:
            continue
        state = getattr(scene, "footwork_state", None)
        if state is None:
            continue
        do_regen = (scene_name, arm_name) in regen_items
        for setup in state.setups:
            if (
                setup.armature_object is not None
                and setup.armature_object.name == arm_name
                and setup.live_update
                and setup.path_object is not None
                and (setup.source_action is not None or do_regen)
            ):
                _solve_under_lock(scene, setup, regen_gait=do_regen)
                break

    tag_view3d_redraw()
    return None


def schedule_or_solve_setup(
    scene: bpy.types.Scene,
    setup,
    regen_gait: bool = False,
) -> None:
    """Solve immediately in headless mode or coalesce via 8ms (~120Hz) UI timer."""
    if setup.armature_object is None:
        return
    if bpy.app.background:
        _solve_under_lock(scene, setup, regen_gait=regen_gait)
        return

    global _TIMER_REGISTERED
    pair = (scene.name, setup.armature_object.name)
    if pair not in _PENDING_QUEUE:
        _PENDING_QUEUE.append(pair)
    if regen_gait:
        _REGEN_GAIT_QUEUE.add(pair)
    if not _TIMER_REGISTERED:
        _TIMER_REGISTERED = True
        bpy.app.timers.register(_timer_flush_pending, first_interval=0.008)


@persistent
def on_depsgraph_update_post(scene, depsgraph=None) -> None:
    """Detect curve, ground, or look-at target edits with O(1) playback skip."""
    if is_solving() or scene is None:
        return

    state = getattr(scene, "footwork_state", None)
    if state is None or len(state.setups) == 0:
        return

    has_dg = depsgraph is not None
    updated_ids = set()
    if has_dg:
        for upd in depsgraph.updates:
            if upd.id is not None:
                orig_id = upd.id.original
                updated_ids.add(orig_id)
                if isinstance(orig_id, bpy.types.Action) and "_fw_src_ver" in orig_id:
                    try:
                        orig_id["_fw_src_ver"] = int(orig_id["_fw_src_ver"]) + 1
                    except Exception:
                        pass

    for setup in state.setups:
        if (
            not setup.live_update
            or setup.armature_object is None
            or setup.path_object is None
            or setup.source_action is None
        ):
            continue

        path_obj = setup.path_object
        if path_obj.type != "CURVE" or path_obj.data is None:
            continue

        ground_obj = setup.ground_object
        target_obj = getattr(setup, "look_at_target", None)

        curve_touched = (path_obj in updated_ids) or (path_obj.data in updated_ids)
        ground_touched = (
            setup.ground_mode == "TERRAIN_MESH"
            and ground_obj is not None
            and ((ground_obj in updated_ids) or (ground_obj.data in updated_ids))
        )
        target_touched = False
        if target_obj is not None:
            if target_obj in updated_ids or (
                getattr(target_obj, "data", None) is not None and target_obj.data in updated_ids
            ):
                target_touched = True
            else:
                tad = getattr(target_obj, "animation_data", None)
                if tad is not None and tad.action is not None and tad.action in updated_ids:
                    target_touched = True

        # Fast-path skip during 60fps timeline playback scrubbing when no relevant IDs changed
        if has_dg and updated_ids and not (curve_touched or ground_touched or target_touched):
            continue

        if ground_touched and ground_obj is not None:
            from . import rust_backend

            rust_backend.invalidate_terrain_cache(ground_obj.name)

        sig_changed = False
        if (not has_dg) or (not updated_ids) or curve_touched:
            new_sig = curve_sampler.compute_curve_signature(path_obj)
            sig_changed = new_sig != _CURVE_SIGS.get(path_obj.name)

        ground_sig_changed = False
        if (
            setup.ground_mode == "TERRAIN_MESH"
            and ground_obj is not None
            and ((not has_dg) or (not updated_ids) or ground_touched)
        ):
            gsig = _compute_ground_signature(ground_obj)
            ground_sig_changed = gsig != _GROUND_SIGS.get(ground_obj.name)

        target_sig_changed = False
        if target_obj is not None and ((not has_dg) or (not updated_ids) or target_touched):
            tsig = _compute_target_signature(target_obj)
            target_sig_changed = tsig != _TARGET_SIGS.get(target_obj.name)

        if (
            sig_changed
            or ground_touched
            or ground_sig_changed
            or target_sig_changed
        ):
            schedule_or_solve_setup(scene, setup)


@persistent
def on_load_post(_dummy=None) -> None:
    """Clear volatile runtime caches whenever a .blend file is loaded."""
    _CURVE_SIGS.clear()
    _GROUND_SIGS.clear()
    _TARGET_SIGS.clear()
    _PENDING_QUEUE.clear()
    _CROWD_PENDING_QUEUE.clear()
    _REGEN_GAIT_QUEUE.clear()
    _OVERLAY_BATCH_CACHE.clear()
    _HEATMAP_BATCH_CACHE.clear()
    _TRAJ_BATCH_CACHE.clear()
    try:
        from . import viewport_gizmos

        viewport_gizmos.clear_gizmo_caches()
    except Exception:
        pass
    footwork_solver.clear_runtime_caches()


def _build_overlay_batches(
    shader,
    steps: list[dict],
    markers: list[dict],
    left_col: tuple,
    right_col: tuple,
) -> list[tuple[tuple, object]]:
    from gpu_extras.batch import batch_for_shader

    neutral_col = (0.85, 0.95, 0.35, 0.85)
    batches_by_color: dict[tuple, list[Vector]] = {
        left_col: [],
        right_col: [],
        neutral_col: [],
    }
    for mc in _MARKER_COLORS.values():
        batches_by_color.setdefault(mc, [])

    up = Vector((0.0, 0.0, 1.0))

    for st in steps:
        pos = st["pos"] + Vector((0.0, 0.0, 0.008))
        fwd = st["fwd"]
        if fwd.length_squared < 1e-8:
            fwd = Vector((0.0, -1.0, 0.0))
        else:
            fwd = fwd.normalized()
        right = fwd.cross(up).normalized()

        half_l = 0.09
        half_w = 0.045
        c0 = pos + fwd * half_l - right * half_w
        c1 = pos + fwd * half_l + right * half_w
        c2 = pos - fwd * half_l + right * half_w
        c3 = pos - fwd * half_l - right * half_w
        tip = pos + fwd * (half_l + 0.05)

        side = st.get("side", "")
        col = left_col if side == "L" else (right_col if side == "R" else neutral_col)
        pts = batches_by_color[col]
        pts.extend((c0, c1, c1, c2, c2, c3, c3, c0, pos, tip))

    for mk in markers:
        pos = mk["pos"] + Vector((0.0, 0.0, 0.02))
        col = _MARKER_COLORS.get(mk.get("type", ""), neutral_col)
        r = 0.14
        dx = Vector((r, 0.0, 0.0))
        dy = Vector((0.0, r, 0.0))
        p_n = pos + dy
        p_e = pos + dx
        p_s = pos - dy
        p_w = pos - dx
        top = pos + Vector((0.0, 0.0, 0.35))
        pts = batches_by_color.setdefault(col, [])
        pts.extend((p_n, p_e, p_e, p_s, p_s, p_w, p_w, p_n, pos, top))
        # Draw ballistic parabolic arc preview for JUMP events
        if mk.get("type") == "JUMP" and "pos_end" in mk:
            p_end = mk["pos_end"] + Vector((0.0, 0.0, 0.02))
            h_arc = max(0.05, float(mk.get("height", 0.55)))
            segs = 14
            prev_p = pos
            for s_i in range(1, segs + 1):
                u = float(s_i) / float(segs)
                cur_p = pos.lerp(p_end, u) + Vector((0.0, 0.0, 4.0 * h_arc * u * (1.0 - u)))
                pts.extend((prev_p, cur_p))
                prev_p = cur_p

    built: list[tuple[tuple, object]] = []
    for col, pts in batches_by_color.items():
        if not pts:
            continue
        batch = batch_for_shader(shader, "LINES", {"pos": pts})
        built.append((col, batch))
    return built


def _draw_footsteps_3d() -> None:
    """Vulkan/OpenGL-safe cached 3D Viewport overlay: footsteps, markers, heatmap & foot arcs."""
    if bpy.app.background:
        return
    context = bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    state = getattr(scene, "footwork_state", None)
    if state is None or len(state.setups) == 0:
        return

    idx = max(0, min(state.active_setup_index, len(state.setups) - 1))
    setup = state.setups[idx]
    if setup.armature_object is None:
        return

    show_steps = bool(setup.show_footstep_overlay)
    hm_mode = str(getattr(setup, "path_heatmap_mode", "OFF"))
    show_hm = hm_mode != "OFF" and setup.path_object is not None
    show_traj = bool(getattr(setup, "show_foot_trajectories", False))

    preview_pt = None
    try:
        from . import viewport_gizmos

        preview_pt = viewport_gizmos.get_preview_point()
    except Exception:
        preview_pt = None

    if not (show_steps or show_hm or show_traj or preview_pt is not None):
        return

    import gpu
    from gpu_extras.batch import batch_for_shader

    arm_name = setup.armature_object.name
    rev = footwork_solver.get_overlay_revision(arm_name)
    left_col = (0.15, 0.85, 0.95, 0.85)
    right_col = (1.0, 0.55, 0.15, 0.85)

    addon_entry = context.preferences.addons.get(__package__)
    if addon_entry is not None and hasattr(addon_entry, "preferences"):
        prefs = addon_entry.preferences
        left_col = tuple(prefs.overlay_left_color)
        right_col = tuple(prefs.overlay_right_color)

    gpu.state.blend_set("ALPHA")
    try:
        # 1. Planted footsteps & event markers
        if show_steps:
            steps = footwork_solver.get_overlay_footsteps(arm_name)
            markers = footwork_solver.get_overlay_markers(arm_name)
            if steps or markers:
                shader_u = gpu.shader.from_builtin("UNIFORM_COLOR")
                cache_key = (arm_name, rev, left_col, right_col)
                built_batches = _OVERLAY_BATCH_CACHE.get(cache_key)
                if built_batches is None:
                    if len(_OVERLAY_BATCH_CACHE) > 32:
                        _OVERLAY_BATCH_CACHE.clear()
                    built_batches = _build_overlay_batches(
                        shader_u, steps, markers, left_col, right_col
                    )
                    _OVERLAY_BATCH_CACHE[cache_key] = built_batches
                gpu.state.line_width_set(2.0)
                shader_u.bind()
                for col, batch in built_batches:
                    shader_u.uniform_float("color", col)
                    batch.draw(shader_u)

        # 2. Speed / Slope / Curvature Heatmap Overlay (Vulkan-safe SMOOTH_COLOR)
        if show_hm:
            hm_key = (arm_name, rev, hm_mode)
            hm_batch = _HEATMAP_BATCH_CACHE.get(hm_key)
            shader_s = gpu.shader.from_builtin("SMOOTH_COLOR")
            if hm_batch is None:
                fps = scene.render.fps / max(1e-6, scene.render.fps_base)
                hm_pts, hm_cols = footwork_solver.get_overlay_heatmap(
                    arm_name, mode=hm_mode, path_obj=setup.path_object, fps=fps
                )
                if len(hm_pts) >= 2:
                    if len(_HEATMAP_BATCH_CACHE) > 24:
                        _HEATMAP_BATCH_CACHE.clear()
                    hm_batch = batch_for_shader(
                        shader_s,
                        "LINE_STRIP",
                        {"pos": hm_pts, "color": hm_cols},
                    )
                    _HEATMAP_BATCH_CACHE[hm_key] = hm_batch
            if hm_batch is not None:
                gpu.state.line_width_set(4.5)
                shader_s.bind()
                hm_batch.draw(shader_s)

        # 3. Live Foot-Arc Trajectories & Keyframe Dots
        if show_traj:
            traj_data = footwork_solver.get_overlay_trajectories(arm_name)
            if traj_data:
                show_keys = bool(getattr(setup, "trajectory_show_keys", True))
                win_f = int(getattr(setup, "trajectory_window_frames", 60))
                cur_f = int(scene.frame_current) if win_f > 0 else 0
                traj_key = (arm_name, rev, show_keys, win_f, cur_f, left_col, right_col)
                t_batches = _TRAJ_BATCH_CACHE.get(traj_key)
                shader_u = gpu.shader.from_builtin("UNIFORM_COLOR")
                if t_batches is None:
                    if len(_TRAJ_BATCH_CACHE) > 24:
                        _TRAJ_BATCH_CACHE.clear()
                    line_batches: list[tuple[tuple, object]] = []
                    smooth_dots: list[tuple[float, float, float]] = []
                    vector_dots: list[tuple[float, float, float]] = []
                    neutral_arc = (0.85, 0.95, 0.35, 0.9)
                    for _fn, td in traj_data.items():
                        pts_f = td["points"]
                        frames_f = td["frames"]
                        n_p = len(pts_f)
                        if n_p < 2:
                            continue
                        side = td.get("side", "")
                        col = left_col if side == "L" else (right_col if side == "R" else neutral_arc)
                        kf_set = td.get("key_frames", set())
                        vf_set = td.get("vector_frames", set())
                        seg_pts: list[tuple[float, float, float]] = []
                        for i in range(n_p):
                            fi = frames_f[i]
                            if win_f > 0 and abs(fi - cur_f) > win_f:
                                continue
                            if i + 1 < n_p and (win_f <= 0 or abs(frames_f[i + 1] - cur_f) <= win_f):
                                seg_pts.append(pts_f[i])
                                seg_pts.append(pts_f[i + 1])
                            if show_keys and fi in kf_set:
                                if fi in vf_set:
                                    vector_dots.append(pts_f[i])
                                else:
                                    smooth_dots.append(pts_f[i])
                        if seg_pts:
                            line_batches.append(
                                (col, batch_for_shader(shader_u, "LINES", {"pos": seg_pts}))
                            )
                    t_batches = {
                        "lines": line_batches,
                        "smooth": batch_for_shader(shader_u, "POINTS", {"pos": smooth_dots})
                        if smooth_dots
                        else None,
                        "vector": batch_for_shader(shader_u, "POINTS", {"pos": vector_dots})
                        if vector_dots
                        else None,
                    }
                    _TRAJ_BATCH_CACHE[traj_key] = t_batches

                shader_u.bind()
                gpu.state.line_width_set(2.2)
                for col, lb in t_batches["lines"]:
                    shader_u.uniform_float("color", col)
                    lb.draw(shader_u)
                if show_keys:
                    gpu.state.point_size_set(6.0)
                    if t_batches["smooth"] is not None:
                        shader_u.uniform_float("color", (0.25, 1.0, 0.55, 0.95))
                        t_batches["smooth"].draw(shader_u)
                    if t_batches["vector"] is not None:
                        gpu.state.point_size_set(7.5)
                        shader_u.uniform_float("color", (1.0, 1.0, 1.0, 1.0))
                        t_batches["vector"].draw(shader_u)

        # 4. Interactive click-to-place reticle preview
        if preview_pt is not None:
            shader_u = gpu.shader.from_builtin("UNIFORM_COLOR")
            pv = Vector(preview_pt) + Vector((0.0, 0.0, 0.05))
            r = 0.22
            cross = [
                pv - Vector((r, 0.0, 0.0)),
                pv + Vector((r, 0.0, 0.0)),
                pv - Vector((0.0, r, 0.0)),
                pv + Vector((0.0, r, 0.0)),
                pv,
                pv + Vector((0.0, 0.0, 0.5)),
            ]
            b_prev = batch_for_shader(shader_u, "LINES", {"pos": cross})
            gpu.state.line_width_set(3.0)
            shader_u.bind()
            shader_u.uniform_float("color", (1.0, 0.96, 0.22, 1.0))
            b_prev.draw(shader_u)
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


def register() -> None:
    global _DRAW_HANDLE
    if on_depsgraph_update_post not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(on_depsgraph_update_post)
    if on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(on_load_post)

    if not bpy.app.background and _DRAW_HANDLE is None:
        _DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(
            _draw_footsteps_3d, (), "WINDOW", "POST_VIEW"
        )


def unregister() -> None:
    global _DRAW_HANDLE, _TIMER_REGISTERED, _CROWD_TIMER_REGISTERED, _SUPPRESS_DEPTH, _IS_SOLVING
    if _DRAW_HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        _DRAW_HANDLE = None

    if bpy.app.timers.is_registered(_timer_flush_pending):
        bpy.app.timers.unregister(_timer_flush_pending)
    if bpy.app.timers.is_registered(_timer_flush_crowd_pending):
        bpy.app.timers.unregister(_timer_flush_crowd_pending)
    _TIMER_REGISTERED = False
    _CROWD_TIMER_REGISTERED = False
    _PENDING_QUEUE.clear()
    _CROWD_PENDING_QUEUE.clear()
    _REGEN_GAIT_QUEUE.clear()
    _OVERLAY_BATCH_CACHE.clear()
    _HEATMAP_BATCH_CACHE.clear()
    _TRAJ_BATCH_CACHE.clear()
    try:
        from . import viewport_gizmos

        viewport_gizmos.clear_gizmo_caches()
    except Exception:
        pass
    _SUPPRESS_DEPTH = 0
    _IS_SOLVING = False

    if on_depsgraph_update_post in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(on_depsgraph_update_post)
    if on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load_post)

    _CURVE_SIGS.clear()
    _GROUND_SIGS.clear()
    _TARGET_SIGS.clear()
    footwork_solver.clear_runtime_caches()
