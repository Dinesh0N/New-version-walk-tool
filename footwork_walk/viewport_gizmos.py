# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive 3D Viewport path-event gizmos and click-to-place modal tool."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import bpy
from bpy.props import EnumProperty
from mathutils import Matrix, Vector

from . import curve_sampler, live_handlers


_POLYLINE_CACHE: dict[str, tuple[tuple, list[tuple[float, float, float]], list[float], float]] = {}
_PREVIEW_POINT: Optional[tuple[float, float, float]] = None

_GIZMO_COLORS = {
    "PAUSE": (0.98, 0.28, 0.28),
    "SPEED": (1.0, 0.80, 0.18),
    "GAIT": (0.22, 0.92, 0.42),
    "FACING": (0.76, 0.38, 1.0),
    "JUMP": (0.12, 0.96, 0.92),
}


def get_preview_point() -> Optional[tuple[float, float, float]]:
    return _PREVIEW_POINT


def clear_gizmo_caches() -> None:
    global _PREVIEW_POINT
    _POLYLINE_CACHE.clear()
    _PREVIEW_POINT = None


def project_point_to_polyline_factor(
    point_3d: Sequence[float],
    polyline_pts: Sequence[Sequence[float]],
    cum_lengths: Sequence[float],
) -> float:
    """Return normalized arc-length factor in ``[0.0, 1.0]`` of closest point on polyline."""
    n = len(polyline_pts)
    if n < 2 or len(cum_lengths) < n:
        return 0.0
    total_len = float(cum_lengths[-1])
    if total_len <= 1e-8:
        return 0.0

    px, py, pz = float(point_3d[0]), float(point_3d[1]), float(point_3d[2])
    best_dist2 = float("inf")
    best_s = 0.0

    for i in range(n - 1):
        a = polyline_pts[i]
        b = polyline_pts[i + 1]
        ax, ay, az = float(a[0]), float(a[1]), float(a[2])
        dx = float(b[0]) - ax
        dy = float(b[1]) - ay
        dz = float(b[2]) - az
        seg2 = dx * dx + dy * dy + dz * dz
        if seg2 <= 1e-12:
            t = 0.0
        else:
            t = ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / seg2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        cx = ax + dx * t
        cy = ay + dy * t
        cz = az + dz * t
        ex = px - cx
        ey = py - cy
        ez = pz - cz
        d2 = ex * ex + ey * ey + ez * ez
        if d2 < best_dist2:
            best_dist2 = d2
            s0 = float(cum_lengths[i])
            s1 = float(cum_lengths[i + 1])
            best_s = s0 + (s1 - s0) * t

    return max(0.0, min(1.0, best_s / total_len))


def project_ray_to_polyline_factor(
    ray_origin: Sequence[float],
    ray_dir: Sequence[float],
    polyline_pts: Sequence[Sequence[float]],
    cum_lengths: Sequence[float],
) -> tuple[float, tuple[float, float, float]]:
    """Find closest approach between a 3D camera ray and a curve polyline."""
    n = len(polyline_pts)
    if n < 2 or len(cum_lengths) < n:
        return 0.5, (0.0, 0.0, 0.0)
    total_len = float(cum_lengths[-1])
    if total_len <= 1e-8:
        p0 = polyline_pts[0]
        return 0.0, (float(p0[0]), float(p0[1]), float(p0[2]))

    ox, oy, oz = float(ray_origin[0]), float(ray_origin[1]), float(ray_origin[2])
    rx, ry, rz = float(ray_dir[0]), float(ray_dir[1]), float(ray_dir[2])
    rlen = math.sqrt(rx * rx + ry * ry + rz * rz)
    if rlen <= 1e-10:
        return project_point_to_polyline_factor(ray_origin, polyline_pts, cum_lengths), (
            float(polyline_pts[0][0]),
            float(polyline_pts[0][1]),
            float(polyline_pts[0][2]),
        )
    rx /= rlen
    ry /= rlen
    rz /= rlen

    best_d2 = float("inf")
    best_s = 0.0
    best_pt = (float(polyline_pts[0][0]), float(polyline_pts[0][1]), float(polyline_pts[0][2]))

    for i in range(n - 1):
        a = polyline_pts[i]
        b = polyline_pts[i + 1]
        ax, ay, az = float(a[0]), float(a[1]), float(a[2])
        sx = float(b[0]) - ax
        sy = float(b[1]) - ay
        sz = float(b[2]) - az

        # Solve closest points between ray O + u*R (u >= 0) and segment A + t*S (0 <= t <= 1)
        wx = ox - ax
        wy = oy - ay
        wz = oz - az
        a_dot = 1.0  # R.R
        b_dot = rx * sx + ry * sy + rz * sz  # R.S
        c_dot = sx * sx + sy * sy + sz * sz  # S.S
        d_dot = rx * wx + ry * wy + rz * wz  # R.W
        e_dot = sx * wx + sy * wy + sz * wz  # S.W
        denom = a_dot * c_dot - b_dot * b_dot

        if c_dot <= 1e-12:
            t = 0.0
            u = max(0.0, -d_dot)
        elif abs(denom) <= 1e-10:
            t = 0.0
            u = max(0.0, -d_dot)
        else:
            t = (a_dot * e_dot - b_dot * d_dot) / denom
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            u = (b_dot * t - d_dot) / a_dot
            if u < 0.0:
                u = 0.0
                t = max(0.0, min(1.0, e_dot / c_dot))

        px = ax + sx * t
        py = ay + sy * t
        pz = az + sz * t
        qx = ox + rx * u
        qy = oy + ry * u
        qz = oz + rz * u
        ex = px - qx
        ey = py - qy
        ez = pz - qz
        d2 = ex * ex + ey * ey + ez * ez
        if d2 < best_d2:
            best_d2 = d2
            s0 = float(cum_lengths[i])
            s1 = float(cum_lengths[i + 1])
            best_s = s0 + (s1 - s0) * t
            best_pt = (px, py, pz)

    return max(0.0, min(1.0, best_s / total_len)), best_pt


def get_curve_polyline_cached(
    path_obj: bpy.types.Object,
    n_samples: int = 128,
) -> tuple[list[tuple[float, float, float]], list[float], float]:
    """Return cached ``(pts, cum_lengths, total_len)`` for a Blender Curve object."""
    sig = curve_sampler.compute_curve_signature(path_obj)
    cached = _POLYLINE_CACHE.get(path_obj.name)
    if cached is not None and cached[0] == sig:
        return cached[1], cached[2], cached[3]

    sampler = curve_sampler.CurveArcLengthSampler(path_obj, samples_per_segment=24)
    total_len = max(1e-5, float(sampler.total_length))
    m = max(16, int(n_samples))
    pts: list[tuple[float, float, float]] = []
    cum: list[float] = []
    for k in range(m):
        s = total_len * (float(k) / float(m - 1))
        p = sampler.sample(s).position
        pts.append((float(p.x), float(p.y), float(p.z)))
        cum.append(s)

    if len(_POLYLINE_CACHE) > 24:
        _POLYLINE_CACHE.clear()
    _POLYLINE_CACHE[path_obj.name] = (sig, pts, cum, total_len)
    return pts, cum, total_len


def _sample_polyline_point(
    pts: Sequence[tuple[float, float, float]],
    cum: Sequence[float],
    factor: float,
) -> Vector:
    if not pts:
        return Vector((0.0, 0.0, 0.0))
    if len(pts) == 1:
        return Vector(pts[0])
    f = max(0.0, min(1.0, float(factor)))
    target_s = f * float(cum[-1])
    # Binary search
    lo = 0
    hi = len(cum) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if cum[mid] <= target_s:
            lo = mid
        else:
            hi = mid
    s0 = float(cum[lo])
    s1 = float(cum[hi])
    t = 0.0 if s1 <= s0 + 1e-8 else (target_s - s0) / (s1 - s0)
    a = pts[lo]
    b = pts[hi]
    return Vector(
        (
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        )
    )


def _active_setup(context):
    scene = getattr(context, "scene", None)
    if scene is None:
        return None
    state = getattr(scene, "footwork_state", None)
    if state is None or len(state.setups) == 0:
        return None
    idx = max(0, min(state.active_setup_index, len(state.setups) - 1))
    return state.setups[idx]


class FOOTWORK_GGT_path_events(bpy.types.GizmoGroup):
    """Interactive 3D path-event drag handles snapped directly along the walk curve."""

    bl_idname = "FOOTWORK_GGT_path_events"
    bl_label = "FootWork Path Event Handles"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        if bpy.app.background:
            return False
        setup = _active_setup(context)
        if setup is None or setup.path_object is None or setup.path_object.type != "CURVE":
            return False
        if not getattr(setup, "show_event_gizmos", True):
            return False
        return len(setup.path_events) > 0

    def _sync_gizmos(self, context) -> None:
        setup = _active_setup(context)
        if setup is None or setup.path_object is None:
            self.gizmos.clear()
            return

        try:
            pts, cum, _total_len = get_curve_polyline_cached(setup.path_object)
        except Exception:
            self.gizmos.clear()
            return

        enabled_indices = [i for i, ev in enumerate(setup.path_events) if ev.enabled]
        if len(self.gizmos) != len(enabled_indices):
            self.gizmos.clear()
            for _ in enabled_indices:
                gz = self.gizmos.new("GIZMO_GT_move_3d")
                gz.draw_style = "RING_2D"
                gz.scale_basis = 0.22
                gz.line_width = 2.5
                gz.use_draw_modal = True

        scene = context.scene
        active_ev_idx = int(getattr(setup, "active_event_index", -1))

        for gz, ev_idx in zip(self.gizmos, enabled_indices):
            ev = setup.path_events[ev_idx]
            pos = _sample_polyline_point(pts, cum, float(ev.path_factor)) + Vector((0.0, 0.0, 0.14))
            gz.matrix_basis = Matrix.Identity(4)
            base_col = _GIZMO_COLORS.get(ev.event_type, (0.95, 0.95, 0.25))
            gz.color = base_col
            gz.alpha = 0.92 if ev_idx == active_ev_idx else 0.72
            gz.color_highlight = (1.0, 1.0, 1.0)
            gz.alpha_highlight = 1.0
            gz.scale_basis = 0.27 if ev_idx == active_ev_idx else 0.21

            def _make_get(event_i: int):
                def _get():
                    s_cur = _active_setup(bpy.context)
                    if (
                        s_cur is None
                        or s_cur.path_object is None
                        or event_i >= len(s_cur.path_events)
                    ):
                        return (0.0, 0.0, 0.0)
                    p_pts, p_cum, _ = get_curve_polyline_cached(s_cur.path_object)
                    p_v = _sample_polyline_point(
                        p_pts, p_cum, float(s_cur.path_events[event_i].path_factor)
                    )
                    return (float(p_v.x), float(p_v.y), float(p_v.z) + 0.14)

                return _get

            def _make_set(event_i: int):
                def _set(val):
                    ctx = bpy.context
                    s_cur = _active_setup(ctx)
                    if (
                        s_cur is None
                        or s_cur.path_object is None
                        or event_i >= len(s_cur.path_events)
                    ):
                        return
                    p_pts, p_cum, _ = get_curve_polyline_cached(s_cur.path_object)
                    new_fac = project_point_to_polyline_factor(
                        (float(val[0]), float(val[1]), float(val[2]) - 0.14),
                        p_pts,
                        p_cum,
                    )
                    ev_cur = s_cur.path_events[event_i]
                    if abs(float(ev_cur.path_factor) - new_fac) > 1e-4:
                        s_cur.active_event_index = event_i
                        live_handlers.push_suppress()
                        try:
                            ev_cur.path_factor = new_fac
                        finally:
                            live_handlers.pop_suppress()
                        if s_cur.live_update and ctx.scene is not None:
                            live_handlers.schedule_or_solve_setup(ctx.scene, s_cur)

                return _set

            gz.target_set_handler("offset", get=_make_get(ev_idx), set=_make_set(ev_idx))
            # Touch position so Blender updates bounding sphere immediately
            _ = pos

    def setup(self, context):
        self._sync_gizmos(context)

    def refresh(self, context):
        self._sync_gizmos(context)


class FOOTWORK_OT_place_event_on_path(bpy.types.Operator):
    """Click directly along the 3D path curve to place a Pause, Speed, Gait, Facing, or Jump event"""

    bl_idname = "footwork.place_event_on_path"
    bl_label = "Place Event on Path (3D)"
    bl_options = {"REGISTER", "UNDO"}

    event_type: EnumProperty(
        name="Event Type",
        items=[
            ("PAUSE", "Pause / Stop", ""),
            ("SPEED", "Speed Change", ""),
            ("GAIT", "Gait Switch", ""),
            ("FACING", "Facing / Strafe", ""),
            ("JUMP", "Jump / Gap / Drop", ""),
        ],
        default="JUMP",
    )

    _factor: float = 0.5

    def invoke(self, context, event):
        global _PREVIEW_POINT
        setup = _active_setup(context)
        if setup is None or setup.path_object is None or setup.path_object.type != "CURVE":
            self.report({"ERROR"}, "Select an active FootWork setup with a Path Curve first.")
            return {"CANCELLED"}
        if context.area is None or context.area.type != "VIEW_3D":
            # Fallback if invoked outside 3D Viewport: add at playhead
            return self.execute(context)

        self._update_from_mouse(context, event)
        context.window_manager.modal_handler_add(self)
        context.area.header_text_set(
            f"FootWork Place {self.event_type}: LMB on path ({self._factor * 100.0:.1f}%) | RMB/ESC cancel"
        )
        live_handlers.tag_view3d_redraw()
        return {"RUNNING_MODAL"}

    def _update_from_mouse(self, context, event) -> None:
        global _PREVIEW_POINT
        from bpy_extras import view3d_utils

        setup = _active_setup(context)
        if setup is None or setup.path_object is None:
            return
        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return
        coord = (event.mouse_region_x, event.mouse_region_y)
        ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
        pts, cum, _ = get_curve_polyline_cached(setup.path_object)
        fac, pt = project_ray_to_polyline_factor(ray_origin, ray_dir, pts, cum)
        self._factor = fac
        _PREVIEW_POINT = pt

    def modal(self, context, event):
        global _PREVIEW_POINT
        if event.type == "MOUSEMOVE":
            self._update_from_mouse(context, event)
            if context.area is not None:
                context.area.header_text_set(
                    f"FootWork Place {self.event_type}: LMB on path ({self._factor * 100.0:.1f}%) | RMB/ESC cancel"
                )
            live_handlers.tag_view3d_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            _PREVIEW_POINT = None
            if context.area is not None:
                context.area.header_text_set(None)
            self.execute(context)
            return {"FINISHED"}

        if event.type in {"RIGHTMOUSE", "ESC"}:
            _PREVIEW_POINT = None
            if context.area is not None:
                context.area.header_text_set(None)
            live_handlers.tag_view3d_redraw()
            return {"CANCELLED"}

        return {"PASS_THROUGH"}

    def execute(self, context):
        global _PREVIEW_POINT
        _PREVIEW_POINT = None
        setup = _active_setup(context)
        if setup is None:
            return {"CANCELLED"}
        ev = setup.path_events.add()
        live_handlers.push_suppress()
        try:
            ev.event_type = self.event_type
            ev.path_factor = max(0.0, min(1.0, float(self._factor)))
            ev.enabled = True
            setup.active_event_index = len(setup.path_events) - 1
            setup.show_event_gizmos = True
        finally:
            live_handlers.pop_suppress()
        if setup.live_update and setup.source_action is not None and setup.path_object is not None:
            live_handlers.schedule_or_solve_setup(context.scene, setup)
        live_handlers.tag_view3d_redraw()
        self.report({"INFO"}, f"Placed {self.event_type} event at {ev.path_factor * 100.0:.1f}% along path.")
        return {"FINISHED"}


CLASSES = (
    FOOTWORK_GGT_path_events,
    FOOTWORK_OT_place_event_on_path,
)
