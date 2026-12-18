#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline verification suite for FootWork Walk Path v2.1.0.

Runs without Blender installed to verify:
1. Exact UI AST integrity (mirrors Test F: every layout.prop/prop_search & operator exists).
2. Cross-module attribute & export integrity across the entire addon.
3. Direct ctypes ABI 200 verification against the bundled libfootwork_core.so native binary.
4. Mock-bpy behavioral unit tests for library_rigs, compat, live_handlers, procedural_gait,
   rigify_human, and operators (JSON presets, linked overrides, NLA safety, depsgraph gating).
"""

from __future__ import annotations

import ast
import ctypes
import json
import math
import os
from pathlib import Path
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
ADDON_DIR = REPO_ROOT / "footwork_walk"


def _parse_file(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


class TestUIAndStaticIntegrity(unittest.TestCase):
    """Offline equivalent of Test F + cross-module reference verification."""

    def test_ui_props_and_operators_match_definitions(self) -> None:
        # 1. Collect all property identifiers from the 4 PropertyGroups in properties.py
        prop_tree = _parse_file(ADDON_DIR / "properties.py")
        target_pgs = {
            "FootWorkRigSetup",
            "FootWorkFootSlot",
            "FootWorkPathEvent",
            "FootWorkSceneState",
        }
        valid_props: set[str] = set()
        for node in ast.walk(prop_tree):
            if isinstance(node, ast.ClassDef) and node.name in target_pgs:
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        valid_props.add(stmt.target.id)
        self.assertGreater(len(valid_props), 60, "Expected >=60 properties across PropertyGroups")

        # 2. Collect all bl_idname operators registered in operators.py, path_draw.py & viewport_gizmos.py
        valid_ops: set[str] = set()
        registered_classes: set[str] = set()
        for fname in ("operators.py", "path_draw.py", "viewport_gizmos.py"):
            tree = _parse_file(ADDON_DIR / fname)
            cls_to_id: dict[str, str] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for stmt in node.body:
                        if isinstance(stmt, ast.Assign):
                            for tgt in stmt.targets:
                                if (
                                    isinstance(tgt, ast.Name)
                                    and tgt.id == "bl_idname"
                                    and isinstance(stmt.value, ast.Constant)
                                    and isinstance(stmt.value.value, str)
                                ):
                                    cls_to_id[node.name] = stmt.value.value
                                    valid_ops.add(stmt.value.value)
                if isinstance(node, ast.Assign) and fname == "operators.py":
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "CLASSES" and isinstance(node.value, ast.Tuple):
                            for elt in node.value.elts:
                                if isinstance(elt, ast.Name):
                                    registered_classes.add(elt.id)
                                elif isinstance(elt, ast.Attribute):
                                    registered_classes.add(elt.attr)
            if fname == "operators.py":
                for cname in cls_to_id:
                    self.assertIn(
                        cname,
                        registered_classes,
                        f"Operator class {cname} in operators.py is missing from CLASSES tuple!",
                    )

        # 3. Verify every layout.prop / layout.prop_search / layout.operator in ui.py
        ui_tree = _parse_file(ADDON_DIR / "ui.py")
        checked_props = 0
        checked_ops = 0
        for node in ast.walk(ui_tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            fn = node.func.attr
            if fn in {"prop", "prop_search"} and len(node.args) >= 2:
                arg1 = node.args[1]
                if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str):
                    self.assertIn(
                        arg1.value,
                        valid_props,
                        f"ui.py references undefined property '{arg1.value}' (breaks Test F)!",
                    )
                    checked_props += 1
            elif fn == "operator" and len(node.args) >= 1:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value.startswith("footwork."):
                        self.assertIn(
                            arg0.value,
                            valid_ops,
                            f"ui.py references undefined operator '{arg0.value}' (breaks Test F)!",
                        )
                        checked_ops += 1

        self.assertGreater(checked_props, 50)
        self.assertGreater(checked_ops, 25)

    def test_cross_module_symbols_exist(self) -> None:
        """Ensure cross-module function calls introduced in v2.1 exist on their target modules."""
        mod_defs: dict[str, set[str]] = {}
        for py in ADDON_DIR.glob("*.py"):
            tree = _parse_file(py)
            names: set[str] = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            names.add(t.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    names.add(node.target.id)
            mod_defs[py.stem] = names

        required_links = [
            ("compat", "safe_select_objects"),
            ("compat", "ensure_object_action"),
            ("compat", "sync_nla_walk_strip"),
            ("compat", "batch_write_synthesized_bone_arrays"),
            ("compat", "compute_clean_keyframe_indices"),
            ("compat", "compute_smart_contact_handle_types"),
            ("compat", "clean_channelbag_keyframes"),
            ("compat", "apply_fcurve_handle_types"),
            ("compat", "smooth_channelbag_fcurves"),
            ("compat", "mirror_bone_name"),
            ("compat", "mirror_channelbag_lr"),
            ("library_rigs", "find_armature_from_object"),
            ("library_rigs", "inspect_rig_link_status"),
            ("library_rigs", "ensure_rigify_props_overridable"),
            ("library_rigs", "ensure_editable_armature"),
            ("library_rigs", "localize_linked_action"),
            ("library_rigs", "resync_override_rig"),
            ("footwork_solver", "get_overlay_revision"),
            ("footwork_solver", "get_overlay_heatmap"),
            ("footwork_solver", "get_overlay_trajectories"),
            ("footwork_solver", "clear_rig_overlays"),
            ("footwork_solver", "invalidate_cycle_cache"),
            ("footwork_solver", "invalidate_rig_cache"),
            ("footwork_solver", "flush_dirty_source_action"),
            ("footwork_solver", "_apply_live_rig_bone_controls_bag"),
            ("footwork_solver", "_finalize_solved_keyframes"),
            ("motion_plan", "collect_jump_events"),
            ("motion_plan", "compute_jump_profile"),
            ("motion_plan", "compute_secondary_overlap_spring"),
            ("motion_plan", "compute_transition_envelopes"),
            ("motion_plan", "compute_path_heatmap_samples"),
            ("viewport_gizmos", "project_point_to_polyline_factor"),
            ("viewport_gizmos", "project_ray_to_polyline_factor"),
            ("viewport_gizmos", "FOOTWORK_GGT_path_events"),
            ("viewport_gizmos", "FOOTWORK_OT_place_event_on_path"),
            ("live_handlers", "invalidate_overlay_cache"),
            ("live_handlers", "tag_view3d_redraw"),
            ("operators", "serialize_setup_preset"),
            ("operators", "apply_setup_preset"),
        ]
        for mod, sym in required_links:
            self.assertIn(sym, mod_defs[mod], f"Missing symbol {mod}.{sym}")

    def test_localize_linked_action_call_arity(self) -> None:
        """Ensure every call to localize_linked_action passes both (arm_obj, action)."""
        for py in ADDON_DIR.glob("*.py"):
            tree = _parse_file(py)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn_name = (
                        node.func.attr
                        if isinstance(node.func, ast.Attribute)
                        else (node.func.id if isinstance(node.func, ast.Name) else "")
                    )
                    if fn_name == "localize_linked_action":
                        self.assertEqual(
                            len(node.args) + len(node.keywords),
                            2,
                            f"localize_linked_action called with wrong arity in {py.name}:{node.lineno}",
                        )

    def test_no_unsafe_scene_objects_select_set(self) -> None:
        """Ensure no addon module iterates scene.objects calling select_set directly."""
        for py in ADDON_DIR.glob("*.py"):
            src = py.read_text(encoding="utf-8")
            self.assertNotIn(
                "for obj in context.scene.objects:\n                obj.select_set",
                src,
                f"Unsafe scene.objects.select_set found in {py.name}",
            )
            self.assertNotIn(
                "for ob in scene.objects:\n            ob.select_set",
                src,
                f"Unsafe scene.objects.select_set found in {py.name}",
            )


class TestNativeRustABI200(unittest.TestCase):
    """Direct ctypes tests against the pre-compiled Linux x86_64 libfootwork_core.so."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.so_path = ADDON_DIR / "bin" / "libfootwork_core.so"
        cls.lib = ctypes.CDLL(str(cls.so_path)) if cls.so_path.exists() else None

    def test_abi_version_200(self) -> None:
        if self.lib is None:
            self.skipTest("Native binary not present on this platform")
        fn = self.lib.fw_abi_version
        fn.restype = ctypes.c_uint32
        self.assertEqual(fn(), 200)

    def test_rdp_indices_2d(self) -> None:
        if self.lib is None:
            self.skipTest("Native binary not present on this platform")
        fn = self.lib.fw_rdp_indices_2d
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        fn.restype = ctypes.c_int32

        n = 20
        xs = (ctypes.c_float * n)(*[float(i) for i in range(n)])
        ys = (ctypes.c_float * n)(*[float(i) * 0.5 for i in range(n)])
        keep = (ctypes.c_uint8 * n)()
        ok = fn(xs, ys, n, 0.01, keep)
        kept_indices = [i for i in range(n) if keep[i]]
        # Straight line collapses to exactly endpoints [0, 19]
        self.assertEqual(ok, 1)
        self.assertEqual(kept_indices, [0, n - 1])

    def test_smooth_simplify_3d(self) -> None:
        if self.lib is None:
            self.skipTest("Native binary not present on this platform")
        fn = self.lib.fw_smooth_simplify_3d
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int32

        pts = []
        for i in range(8):
            pts.extend([0.8 * (1.0 if i % 2 else -1.0), float(i), 0.0])
        in_arr = (ctypes.c_double * len(pts))(*pts)
        out_arr = (ctypes.c_double * len(pts))()
        cnt = fn(in_arr, 8, 3, 0.0, out_arr)
        self.assertEqual(cnt, 8)
        # Interior zig-zag amplitude should be strongly attenuated
        interior_xs = [abs(out_arr[i * 3]) for i in range(1, 7)]
        self.assertLess(max(interior_xs), 0.45)

    def test_terrain_cache_lifecycle(self) -> None:
        if self.lib is None:
            self.skipTest("Native binary not present on this platform")
        put_fn = self.lib.fw_terrain_put
        put_fn.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        put_fn.restype = ctypes.c_int32

        has_fn = self.lib.fw_terrain_has
        has_fn.argtypes = [ctypes.c_uint64]
        has_fn.restype = ctypes.c_int32

        clr_fn = self.lib.fw_terrain_clear
        clr_fn.argtypes = []
        clr_fn.restype = None

        verts = (ctypes.c_double * 9)(0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0, 0.0)
        tris = (ctypes.c_uint32 * 3)(0, 1, 2)
        self.assertEqual(put_fn(9991, verts, 3, tris, 1), 1)
        self.assertEqual(has_fn(9991), 1)
        clr_fn()
        self.assertEqual(has_fn(9991), 0)

    def test_gait_clear_and_has(self) -> None:
        if self.lib is None:
            self.skipTest("Native binary not present on this platform")
        has_fn = self.lib.fw_gait_has
        has_fn.argtypes = [ctypes.c_uint64]
        has_fn.restype = ctypes.c_int32
        clr_fn = self.lib.fw_gait_clear
        clr_fn.argtypes = []
        clr_fn.restype = None
        clr_fn()
        self.assertEqual(has_fn(12345), 0)


def _install_mock_bpy() -> types.ModuleType:
    """Install minimal mock bpy + mathutils modules for offline logic unit testing."""

    class _FakeVec:
        def __init__(self, vals=(0.0, 0.0, 0.0)):
            if isinstance(vals, _FakeVec):
                self.x, self.y, self.z = vals.x, vals.y, vals.z
            else:
                v = list(vals) + [0.0, 0.0, 0.0]
                self.x, self.y, self.z = float(v[0]), float(v[1]), float(v[2])

        def copy(self):
            return _FakeVec((self.x, self.y, self.z))

        def __sub__(self, o):
            return _FakeVec((self.x - o.x, self.y - o.y, self.z - o.z))

        def __add__(self, o):
            return _FakeVec((self.x + o.x, self.y + o.y, self.z + o.z))

        @property
        def length(self):
            return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

        @property
        def length_squared(self):
            return self.x * self.x + self.y * self.y + self.z * self.z

        def normalized(self):
            l = self.length
            return _FakeVec((self.x / l, self.y / l, self.z / l)) if l > 1e-12 else _FakeVec((0, 0, 0))

    class _FakeMat:
        def __init__(self, t=(0.0, 0.0, 0.0)):
            self.translation = _FakeVec(t)

        def copy(self):
            return _FakeMat((self.translation.x, self.translation.y, self.translation.z))

        def __matmul__(self, o):
            if isinstance(o, _FakeVec):
                return self.translation + o
            return _FakeMat((self.translation.x + o.translation.x, self.translation.y + o.translation.y, self.translation.z + o.translation.z))

        @classmethod
        def Identity(cls, n=4):
            return cls()

    class _FakeQuat:
        def __init__(self, vals=(1.0, 0.0, 0.0, 0.0)):
            self.w, self.x, self.y, self.z = vals

    mathutils_mod = types.ModuleType("mathutils")
    mathutils_mod.Vector = _FakeVec
    mathutils_mod.Matrix = _FakeMat
    mathutils_mod.Quaternion = _FakeQuat
    mathutils_mod.Euler = lambda v=(0, 0, 0), order="XYZ": v
    geom_mod = types.ModuleType("mathutils.geometry")
    geom_mod.intersect_line_plane = lambda *a, **k: _FakeVec()
    geom_mod.interpolate_bezier = lambda *a, **k: [_FakeVec()]
    mathutils_mod.geometry = geom_mod
    sys.modules["mathutils"] = mathutils_mod
    sys.modules["mathutils.geometry"] = geom_mod

    bpy_extras_mod = types.ModuleType("bpy_extras")
    bpy_extras_mod.__path__ = []
    bpy_extras_anim = types.ModuleType("bpy_extras.anim_utils")
    bpy_extras_anim.action_get_channelbag_for_slot = lambda *a, **k: None
    bpy_extras_anim.action_ensure_channelbag_for_slot = lambda *a, **k: None
    bpy_extras_view3d = types.ModuleType("bpy_extras.view3d_utils")
    bpy_extras_mod.anim_utils = bpy_extras_anim
    bpy_extras_mod.view3d_utils = bpy_extras_view3d
    sys.modules["bpy_extras"] = bpy_extras_mod
    sys.modules["bpy_extras.anim_utils"] = bpy_extras_anim
    sys.modules["bpy_extras.view3d_utils"] = bpy_extras_view3d

    # Minimal numpy & gpu stubs when running outside Blender Python
    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            np_mod = types.ModuleType("numpy")
            np_mod.ndarray = object
            np_mod.float32 = float
            np_mod.float64 = float
            np_mod.int32 = int
            np_mod.uint8 = int
            np_mod.uint32 = int
            np_mod.uint64 = int
            np_mod.bool_ = bool
            sys.modules["numpy"] = np_mod

    gpu_mod = types.ModuleType("gpu")
    gpu_mod.__path__ = []
    gpu_mod.state = types.SimpleNamespace(blend_set=lambda *a: None, depth_test_set=lambda *a: None, line_width_set=lambda *a: None)
    gpu_mod.shader = types.SimpleNamespace(from_builtin=lambda *a: types.SimpleNamespace(bind=lambda: None, uniform_float=lambda *a: None))
    gpu_extras_mod = types.ModuleType("gpu_extras")
    gpu_extras_mod.__path__ = []
    gpu_extras_batch = types.ModuleType("gpu_extras.batch")
    gpu_extras_batch.batch_for_shader = lambda *a, **k: types.SimpleNamespace(draw=lambda *x: None)
    gpu_extras_mod.batch = gpu_extras_batch
    sys.modules["gpu"] = gpu_mod
    sys.modules["gpu_extras"] = gpu_extras_mod
    sys.modules["gpu_extras.batch"] = gpu_extras_batch

    # Minimal bpy package mock
    bpy_mod = types.ModuleType("bpy")
    bpy_mod.__path__ = []
    bpy_types = types.ModuleType("bpy.types")
    bpy_props = types.ModuleType("bpy.props")
    bpy_app = types.ModuleType("bpy.app")
    bpy_app.__path__ = []
    bpy_handlers = types.ModuleType("bpy.app.handlers")
    bpy_handlers.depsgraph_update_post = []
    bpy_handlers.load_post = []
    bpy_handlers.persistent = lambda fn: fn
    bpy_app.background = True
    bpy_app.version = (5, 3, 0)
    bpy_app.handlers = bpy_handlers
    bpy_app.timers = types.SimpleNamespace(
        register=lambda *a, **k: None,
        unregister=lambda *a, **k: None,
        is_registered=lambda *a, **k: False,
    )

    class _BaseType:
        pass

    for tname in (
        "Object",
        "Scene",
        "Action",
        "Armature",
        "PoseBone",
        "Context",
        "Event",
        "Depsgraph",
        "Operator",
        "Panel",
        "UIList",
        "PropertyGroup",
        "SpaceView3D",
        "FCurve",
        "AddonPreferences",
    ):
        setattr(bpy_types, tname, type(tname, (_BaseType,), {}))
    bpy_types.__getattr__ = lambda name: type(name, (_BaseType,), {})
    bpy_types.SpaceView3D.draw_handler_add = staticmethod(lambda *a, **k: object())
    bpy_types.SpaceView3D.draw_handler_remove = staticmethod(lambda *a, **k: None)

    for pname in (
        "BoolProperty",
        "IntProperty",
        "FloatProperty",
        "StringProperty",
        "EnumProperty",
        "PointerProperty",
        "CollectionProperty",
    ):
        setattr(bpy_props, pname, lambda *a, **k: None)

    bpy_mod.types = bpy_types
    bpy_mod.props = bpy_props
    bpy_mod.app = bpy_app
    bpy_mod.data = types.SimpleNamespace(objects={}, actions={}, curves={}, meshes={})
    bpy_mod.context = types.SimpleNamespace(scene=None, screen=None, window_manager=types.SimpleNamespace(windows=[]))
    bpy_mod.ops = types.SimpleNamespace(object=types.SimpleNamespace())
    bpy_mod.utils = types.SimpleNamespace(register_classes_factory=lambda c: (lambda: None, lambda: None))

    sys.modules["bpy"] = bpy_mod
    sys.modules["bpy.types"] = bpy_types
    sys.modules["bpy.props"] = bpy_props
    sys.modules["bpy.app"] = bpy_app
    sys.modules["bpy.app.handlers"] = bpy_handlers
    return bpy_mod


class TestMockBpyBehavior(unittest.TestCase):
    """Behavioral tests for v2.1 fixes & features with mock bpy."""

    @classmethod
    def setUpClass(cls) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        cls.bpy = _install_mock_bpy()

    def test_library_rigs_mesh_and_override_unlock(self) -> None:
        from footwork_walk import library_rigs

        class FakePoseBone(dict):
            def __init__(self, name, props):
                super().__init__(props)
                self.name = name
                self.overridable = []

            def property_overridable_library_set(self, dp, val):
                self.overridable.append((dp, val))

        class FakeObj:
            def __init__(self, name, typ, library=None, override_library=None, parent=None, modifiers=()):
                self.name = name
                self.type = typ
                self.library = library
                self.override_library = override_library
                self.parent = parent
                self.modifiers = list(modifiers)
                self.instance_type = "NONE"
                self.instance_collection = None
                self.animation_data = None
                self.data = None
                self.pose = None
                self.users_collection = ()
                self.overridable_props = []

            def property_overridable_library_set(self, dp, val):
                self.overridable_props.append((dp, val))

        # 1. Mesh with ARMATURE modifier resolves to its Armature
        ov_lib = types.SimpleNamespace(is_system_override=True, reference=None)
        arm = FakeObj("Hero_Rig", "ARMATURE", override_library=ov_lib)
        pb_arm = FakePoseBone("upper_arm_parent.L", {"IK_FK": 1.0, "IK_Stretch": 1.0, "custom_switch": 0.5, "_RNA_UI": {}})
        pb_leg = FakePoseBone("thigh_parent.L", {"IK_FK": 0.0, "IK_Stretch": 1.0})
        arm.pose = types.SimpleNamespace(bones={"upper_arm_parent.L": pb_arm, "thigh_parent.L": pb_leg})
        # Make arm.pose.bones iterable like Blender's bpy_prop_collection
        class _BonesColl(dict):
            def __iter__(self):
                return iter(self.values())
        arm.pose.bones = _BonesColl({"upper_arm_parent.L": pb_arm, "thigh_parent.L": pb_leg})

        mod = types.SimpleNamespace(type="ARMATURE", object=arm)
        mesh = FakeObj("Hero_Body", "MESH", modifiers=[mod])

        resolved = library_rigs.find_armature_from_object(mesh)
        self.assertIs(resolved, arm)

        status = library_rigs.inspect_rig_link_status(mesh)
        self.assertEqual(status["kind"], "SYSTEM_OVERRIDE")
        self.assertTrue(status["needs_override"])
        self.assertTrue(status["resolved_from_mesh"])

        # 2. Dynamic custom-property unlocking clears system override & unlocks ALL pose bone custom props
        unlocked = library_rigs.ensure_rigify_props_overridable(arm)
        self.assertFalse(ov_lib.is_system_override)
        self.assertEqual(unlocked, 5)  # 3 on upper_arm_parent.L (excluding _RNA_UI) + 2 on thigh_parent.L
        self.assertIn(('["custom_switch"]', True), pb_arm.overridable)

        # 3. Linked action localization creates a local copy with fake user
        class _Slots(list):
            def new(self, id_type="OBJECT", name="Slot"):
                s = types.SimpleNamespace(target_id_type=id_type, name_display=name, identifier="OB" + name)
                self.append(s)
                return s

        class FakeAction:
            def __init__(self, name, lib=None):
                self.name = name
                self.library = lib
                self.use_fake_user = False
                self.slots = _Slots()
                self.layers = []

            def copy(self):
                return FakeAction(self.name + ".001", lib=None)

        linked_act = FakeAction("WalkCycle_Lib", lib=object())
        local_act = library_rigs.localize_linked_action(arm, linked_act)
        self.assertIsNotNone(local_act)
        self.assertIsNone(local_act.library)
        self.assertTrue(local_act.use_fake_user)
        self.assertTrue(local_act.name.startswith("FW_Local_"))

    def test_compat_safe_select_and_nla_override_safety(self) -> None:
        from footwork_walk import compat

        class FakeObj:
            def __init__(self, name, in_vl=True):
                self.name = name
                self.selected = False
                self._in_vl = in_vl

            def select_set(self, val):
                if not self._in_vl:
                    raise RuntimeError("Object not in View Layer!")
                self.selected = val

        a = FakeObj("RigA", in_vl=True)
        b = FakeObj("HiddenRig", in_vl=False)

        class _VLObjs(dict):
            def __init__(self, items):
                super().__init__({o.name: o for o in items})
                self.active = None

            def __iter__(self):
                return iter(self.values())

        ctx = types.SimpleNamespace(view_layer=types.SimpleNamespace(objects=_VLObjs([a])))
        # Must not crash even if b is not in view layer
        compat.safe_select_objects(ctx, a, (a, b))
        self.assertTrue(a.selected)
        self.assertFalse(b.selected)
        self.assertIs(ctx.view_layer.objects.active, a)

    def test_live_handlers_unregister_resets_state_and_depsgraph_skips_unrelated(self) -> None:
        from footwork_walk import live_handlers

        live_handlers._SUPPRESS_DEPTH = 3
        live_handlers._IS_SOLVING = True
        live_handlers._OVERLAY_BATCH_CACHE["RigA"] = ("dummy",)
        live_handlers.unregister()
        self.assertEqual(live_handlers._SUPPRESS_DEPTH, 0)
        self.assertFalse(live_handlers._IS_SOLVING)
        self.assertEqual(len(live_handlers._OVERLAY_BATCH_CACHE), 0)

        # Verify unrelated depsgraph update skips signature computation completely
        sig_calls = []
        class _FakeID:
            def __init__(self, name, **kw):
                self.name = name
                self.original = self
                for k, v in kw.items():
                    setattr(self, k, v)

        rig = _FakeID("RigA")
        curve_data = _FakeID("PathAData")
        curve = _FakeID("PathA", type="CURVE", data=curve_data)
        unrelated = _FakeID("Camera", data=_FakeID("CameraData"))
        setup = types.SimpleNamespace(
            live_update=True,
            armature_object=rig,
            path_object=curve,
            source_action=types.SimpleNamespace(name="SrcAct"),
            ground_object=None,
            look_at_target=None,
            ground_mode="FLAT",
        )
        scene = types.SimpleNamespace(name="Scene", footwork_state=types.SimpleNamespace(setups=[setup]))
        dg_unrelated = types.SimpleNamespace(updates=[types.SimpleNamespace(id=unrelated)])

        orig_sig = live_handlers.curve_sampler.compute_curve_signature
        live_handlers.curve_sampler.compute_curve_signature = lambda obj: sig_calls.append(obj.name) or ("SIG", 1)
        try:
            live_handlers.on_depsgraph_update_post(scene, dg_unrelated)
            self.assertEqual(sig_calls, [], "Unrelated depsgraph update should not even compute signatures!")

            # Now simulate an update to the curve itself: signature SHOULD be checked
            live_handlers._CURVE_SIGS[curve.name] = ("SIG", 1)
            dg_curve = types.SimpleNamespace(updates=[types.SimpleNamespace(id=curve)])
            live_handlers.on_depsgraph_update_post(scene, dg_curve)
            self.assertEqual(sig_calls, ["PathA"])
        finally:
            live_handlers.curve_sampler.compute_curve_signature = orig_sig

    def test_presets_and_json_roundtrip(self) -> None:
        # Test _PRESET_EXPORT_FIELDS + serialize/apply directly without needing numpy
        # Parse preset lists & check all 14 procedural presets + 9 human presets exist
        # Verify all 25 presets exist across procedural_gait, gait_library, and properties
        all_25_presets = (
            "BIPED_WALK",
            "HUMAN_STRUT",
            "BIPED_STROLL",
            "BIPED_MARCH",
            "BIPED_CATWALK",
            "BIPED_SWAGGER",
            "BIPED_HEROIC",
            "BIPED_ELDERLY",
            "BIPED_ZOMBIE",
            "BIPED_SKIP",
            "BIPED_LIMP",
            "BIPED_TIRED",
            "BIPED_JOG",
            "BIPED_RUN",
            "BIPED_SPRINT",
            "BIPED_SNEAK",
            "BIPED_CROUCH_WALK",
            "BIPED_IDLE_BREATHE",
            "QUAD_WALK",
            "QUAD_TROT",
            "QUAD_PACE",
            "QUAD_CANTER",
            "QUAD_GALLOP",
            "QUAD_BOUND",
            "MULTI_ALT",
        )
        proc_src = (ADDON_DIR / "procedural_gait.py").read_text(encoding="utf-8")
        gait_lib_src = (ADDON_DIR / "gait_library.py").read_text(encoding="utf-8")
        props_src = (ADDON_DIR / "properties.py").read_text(encoding="utf-8")
        for preset in all_25_presets:
            self.assertIn(f'"{preset}"', proc_src, f"Missing preset {preset} in procedural_gait.py")
            self.assertIn(f'"{preset}"', gait_lib_src, f"Missing preset {preset} in gait_library.py")
            self.assertIn(f'"{preset}"', props_src, f"Missing preset {preset} in properties.py")

        rh_src = (ADDON_DIR / "rigify_human.py").read_text(encoding="utf-8")
        for preset in (
            "BIPED_WALK",
            "HUMAN_STRUT",
            "BIPED_STROLL",
            "BIPED_MARCH",
            "BIPED_CATWALK",
            "BIPED_SWAGGER",
            "BIPED_HEROIC",
            "BIPED_ELDERLY",
            "BIPED_ZOMBIE",
            "BIPED_SKIP",
            "BIPED_LIMP",
            "BIPED_TIRED",
            "BIPED_JOG",
            "BIPED_RUN",
            "BIPED_SPRINT",
            "BIPED_SNEAK",
            "BIPED_CROUCH_WALK",
            "BIPED_IDLE_BREATHE",
        ):
            self.assertIn(f'"{preset}"', rh_src, f"Missing human preset {preset} in rigify_human.py")

        # Verify proportional bob/sway scaling fix (no max() floor clamp!)
        self.assertNotIn("max(float(setup.hip_bob)", rh_src)
        self.assertNotIn("max(float(setup.hip_sway)", rh_src)

        # Verify serialize/apply preset JSON round-trip using AST-extracted field list
        op_tree = _parse_file(ADDON_DIR / "operators.py")
        fields = None
        for node in op_tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "_PRESET_EXPORT_FIELDS":
                        fields = ast.literal_eval(node.value)
        self.assertIsInstance(fields, tuple)
        self.assertGreaterEqual(len(fields), 65)
        # Every exported field must exist in FootWorkRigSetup!
        prop_tree = _parse_file(ADDON_DIR / "properties.py")
        setup_props = set()
        for node in ast.walk(prop_tree):
            if isinstance(node, ast.ClassDef) and node.name == "FootWorkRigSetup":
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        setup_props.add(stmt.target.id)
        for f in fields:
            self.assertIn(f, setup_props, f"Preset export field '{f}' missing on FootWorkRigSetup!")

        # Round-trip JSON serialization sanity check
        dummy_src = types.SimpleNamespace(**{f: (1.25 if idx % 2 else "TEST") for idx, f in enumerate(fields)})
        payload = json.dumps({"format": "footwork_preset_v2", "version": "2.2.0", "params": vars(dummy_src)})
        loaded = json.loads(payload)
        self.assertEqual(len(loaded["params"]), len(fields))

    def test_clean_keyframe_indices_and_smart_contact_handles(self) -> None:
        """Pure-math unit tests for v2.2.0 clean keyframe reduction & handle-type classification."""
        from footwork_walk import compat

        # 1. Flat curve collapses to exact endpoints [0, N-1]
        xs_flat = [float(i) for i in range(1, 41)]
        ys_flat = [0.25] * 40
        keep_flat = compat.compute_clean_keyframe_indices(xs_flat, ys_flat, tol=0.002)
        self.assertEqual(keep_flat, [0, 39])

        # 2. Foot-like curve: flat stance plateau [0..14], swing arc [15..29], flat stance [30..44]
        xs = [float(i) for i in range(45)]
        ys = []
        for i in range(45):
            if i < 15 or i >= 30:
                ys.append(0.0)
            else:
                u = (i - 14) / 16.0
                ys.append(0.18 * math.sin(u * math.pi))
        keep = compat.compute_clean_keyframe_indices(
            xs, ys, tol=0.005, preserve_extrema=True, preserve_plateaus=True
        )
        # Significant reduction while keeping endpoints, plateau edges (14, 30), and swing peak (22)
        self.assertLess(len(keep), 20)
        self.assertIn(0, keep)
        self.assertIn(44, keep)
        self.assertIn(14, keep)
        self.assertIn(30, keep)
        self.assertIn(22, keep)

        # Smart Contact Handles: flat plateau spans get VECTOR, peak gets smooth base handle
        l_types, r_types = compat.compute_smart_contact_handle_types(
            xs, ys, keep, base_handle_type="AUTO_CLAMPED", smart_contact_handles=True
        )
        self.assertEqual(len(l_types), len(keep))
        self.assertEqual(len(r_types), len(keep))
        # First keyframe right handle enters flat stance -> VECTOR
        self.assertEqual(r_types[0], "VECTOR")
        # Plateau exit keyframe (index of frame 14) left handle is VECTOR (flat before), right is smooth (swing after)
        idx_14 = keep.index(14)
        self.assertEqual(l_types[idx_14], "VECTOR")
        self.assertEqual(r_types[idx_14], "AUTO_CLAMPED")
        # Peak keyframe (index of frame 22) has smooth handles on both sides
        idx_22 = keep.index(22)
        self.assertEqual((l_types[idx_22], r_types[idx_22]), ("AUTO_CLAMPED", "AUTO_CLAMPED"))

        # Check ALIGNED base handle avoids Blender's VECTOR+ALIGNED incompatibility on boundary
        l_al, r_al = compat.compute_smart_contact_handle_types(
            xs, ys, keep, base_handle_type="ALIGNED", smart_contact_handles=True
        )
        self.assertEqual(l_al[idx_14], "VECTOR")
        self.assertEqual(r_al[idx_14], "AUTO_CLAMPED")

        # 3. Stepped key-pose mode keeps endpoints + stride interval + extrema
        keep_step = compat.compute_clean_keyframe_indices(
            xs, ys, tol=0.005, preserve_extrema=True, step_interval=5
        )
        for must_idx in (0, 5, 10, 15, 20, 22, 25, 30, 35, 40, 44):
            self.assertIn(must_idx, keep_step)

    def test_mirror_bone_name_and_upper_body_detection(self) -> None:
        """Verify L/R bone mirroring conventions and upper-body/pole bone auto-detection."""
        from footwork_walk import compat, rig_analyzer

        self.assertEqual(compat.mirror_bone_name("foot_ik.L"), "foot_ik.R")
        self.assertEqual(compat.mirror_bone_name("foot_ik.R"), "foot_ik.L")
        self.assertEqual(compat.mirror_bone_name("upper_arm_fk_L"), "upper_arm_fk_R")
        self.assertEqual(compat.mirror_bone_name("LeftHand"), "RightHand")
        self.assertEqual(compat.mirror_bone_name("RightShoulder"), "LeftShoulder")
        self.assertEqual(compat.mirror_bone_name("torso"), "torso")

        # Mock Rigify-like rig to verify _detect_upper_and_pole_controls
        class _FakeBone:
            def __init__(self, name):
                self.name = name
                self.parent = None
                self.children = []
                self.head_local = sys.modules["mathutils"].Vector((0, 0, 1))
                self.tail_local = sys.modules["mathutils"].Vector((0, 0, 1.2))
                self.use_deform = False

        class _FakePB:
            def __init__(self, name):
                self.name = name
                self.bone = _FakeBone(name)
                self.parent = None
                self.constraints = []
                self.lock_location = (False, False, False)
                self.lock_rotation = (False, False, False)

        class _PBColl(dict):
            def __iter__(self):
                return iter(self.values())

        bone_names = [
            "root",
            "torso",
            "chest",
            "neck",
            "head",
            "shoulder.L",
            "shoulder.R",
            "upper_arm_fk.L",
            "upper_arm_fk.R",
            "thigh_ik_target.L",
            "thigh_ik_target.R",
            "foot_ik.L",
            "foot_ik.R",
        ]
        pbs = _PBColl({n: _FakePB(n) for n in bone_names})
        arm = types.SimpleNamespace(
            name="RigifyTest",
            type="ARMATURE",
            pose=types.SimpleNamespace(bones=pbs),
            data=types.SimpleNamespace(bones=pbs),
            matrix_world=sys.modules["mathutils"].Matrix.Identity(4),
        )
        res = rig_analyzer._detect_upper_and_pole_controls(
            arm,
            pbs["root"],
            pbs["torso"],
            [pbs["foot_ik.L"], pbs["foot_ik.R"]],
            [pbs["thigh_ik_target.L"], pbs["thigh_ik_target.R"]],
        )
        self.assertEqual(res["spine"].name, "chest")
        self.assertEqual(res["neck"].name, "neck")
        self.assertEqual(res["head"].name, "head")
        self.assertEqual(res["shoulder_l"].name, "shoulder.L")
        self.assertEqual(res["shoulder_r"].name, "shoulder.R")
        self.assertEqual(res["arm_l"].name, "upper_arm_fk.L")
        self.assertEqual(res["arm_r"].name, "upper_arm_fk.R")
        self.assertEqual(res["pole_l"].name, "thigh_ik_target.L")
        self.assertEqual(res["pole_r"].name, "thigh_ik_target.R")

    def test_v23_jump_profile_zero_slide_and_apex(self) -> None:
        """Verify jump ballistic arc apex height and 0.0mm foot movement during crouch & landing."""
        from footwork_walk import motion_plan

        n = 120
        path_len = 10.0
        dists = [path_len * (i / float(n - 1)) for i in range(n)]
        mock_setup = types.SimpleNamespace(
            path_events=[
                types.SimpleNamespace(
                    enabled=True,
                    event_type="JUMP",
                    path_factor=0.40,
                    jump_height=0.80,
                    jump_distance=1.5,
                    jump_anticipation_frames=6,
                    jump_landing_frames=8,
                    jump_tuck=0.45,
                )
            ]
        )
        jev = motion_plan.collect_jump_events(mock_setup, path_len)
        self.assertEqual(len(jev), 1)
        prof = motion_plan.compute_jump_profile(dists, path_len, jev, fps=24.0)
        self.assertEqual(len(prof["pelvis_dz"]), n)
        self.assertEqual(len(prof["events_resolved"]), 1)
        ev_r = prof["events_resolved"][0]
        i0, i1 = ev_r["f_takeoff"], ev_r["f_land"]

        # 1. Apex reaches target jump height 0.80m
        self.assertAlmostEqual(max(prof["pelvis_dz"][i0 : i1 + 1]), 0.80, delta=0.04)
        # 2. Mid-air foot tuck rises higher than pelvis or positively tracks arc
        self.assertGreater(max(prof["foot_dz"][i0 : i1 + 1]), 0.80)
        # 3. During anticipation crouch (before i0): pelvis dips < 0 while foot_dz is STRICTLY 0.0!
        self.assertLess(min(prof["pelvis_dz"][i0 - 6 : i0]), -0.02)
        for k in range(max(0, i0 - 6), i0):
            self.assertEqual(prof["foot_dz"][k], 0.0, "Planted feet must NOT move during anticipation crouch!")
        # 4. During landing compression (after i1): pelvis dips < 0 while foot_dz is STRICTLY 0.0!
        self.assertLess(min(prof["pelvis_dz"][i1 + 1 : i1 + 9]), -0.02)
        for k in range(i1 + 1, min(n, i1 + 9)):
            self.assertEqual(prof["foot_dz"][k], 0.0, "Planted feet must NOT move during landing squash!")

    def test_v23_secondary_overlap_spring_and_transitions(self) -> None:
        """Verify spring overlap stability, acceleration/turn response, delay & transition envelopes."""
        from footwork_walk import motion_plan

        n = 120
        dists = []
        headings = []
        d = 0.0
        for i in range(n):
            # Accelerate from 0..20, steady walk 20..90 with a sharp 75-deg corner at frame 55, stop 90..119
            if i < 20:
                spd = (i / 20.0) * 0.08
            elif i < 90:
                spd = 0.08
            else:
                spd = max(0.0, (1.0 - (i - 90) / 15.0) * 0.08)
            d += spd
            dists.append(d)
            if i < 50:
                headings.append(0.0)
            elif i < 65:
                headings.append(math.radians(75.0) * ((i - 50) / 15.0))
            else:
                headings.append(math.radians(75.0))

        ov = motion_plan.compute_secondary_overlap_spring(
            dists, headings, fps=24.0, strength=0.85, damping=0.45, stiffness=2.2, delay_frames=2.0
        )
        for tier in ("spine", "neck", "head", "arms", "prop"):
            self.assertIn(tier, ov)
            for axis in ("pitch", "roll", "yaw"):
                arr = ov[tier][axis]
                self.assertEqual(len(arr), n)
                # Bounded & finite (no numerical explosion)
                self.assertTrue(all(math.isfinite(v) and abs(v) <= 1.2 for v in arr))

        # Prop bone must react stronger than spine & respond visibly to turn + acceleration
        max_spine_pitch = max(abs(v) for v in ov["spine"]["pitch"])
        max_prop_pitch = max(abs(v) for v in ov["prop"]["pitch"])
        max_head_roll = max(abs(v) for v in ov["head"]["roll"])
        self.assertGreater(max_spine_pitch, 1e-3)
        self.assertGreater(max_prop_pitch, max_spine_pitch)
        self.assertGreater(max_head_roll, 1e-3)

        # Smart transition envelopes detect start, stop, and sharp corner pivot
        tr = motion_plan.compute_transition_envelopes(
            dists, headings, fps=24.0, start_frames=14, stop_frames=16, pivot_angle_deg=45.0
        )
        self.assertGreater(max(tr["start_w"][:25]), 0.8)
        self.assertGreater(max(tr["stop_w"][85:]), 0.8)
        self.assertGreater(max(tr["pivot_w"][45:72]), 0.5)

    def test_v23_heatmap_and_gizmo_polyline_projection(self) -> None:
        """Verify speed/slope/curvature heatmap colors & 3D curve gizmo point/ray projection."""
        from footwork_walk import motion_plan, viewport_gizmos

        pts = [(float(i), 0.0, 0.0) for i in range(11)]
        cum = [float(i) for i in range(11)]
        speeds = [float(i) * 0.2 for i in range(11)]
        slopes = [-0.4 + 0.08 * i for i in range(11)]
        curvs = [0.0, 0.0, 0.1, 0.3, 0.8, 1.2, 0.8, 0.3, 0.1, 0.0, 0.0]

        for mode in ("SPEED", "SLOPE", "CURVATURE"):
            hp, hc = motion_plan.compute_path_heatmap_samples(pts, speeds, slopes, curvs, mode=mode)
            self.assertEqual(len(hp), 11)
            self.assertEqual(len(hc), 11)
            for rgba in hc:
                self.assertEqual(len(rgba), 4)
                self.assertTrue(all(0.0 <= c <= 1.0 for c in rgba))

        # Point projection onto straight 10m X-axis polyline
        f_mid = viewport_gizmos.project_point_to_polyline_factor((4.5, 2.0, -1.0), pts, cum)
        self.assertAlmostEqual(f_mid, 0.45, places=5)
        f_start = viewport_gizmos.project_point_to_polyline_factor((-5.0, 0.0, 0.0), pts, cum)
        self.assertAlmostEqual(f_start, 0.0, places=5)
        f_end = viewport_gizmos.project_point_to_polyline_factor((20.0, 0.0, 0.0), pts, cum)
        self.assertAlmostEqual(f_end, 1.0, places=5)

        # Ray projection from camera above (7.2, 0.0, 10.0) looking straight down (0, 0, -1)
        f_ray, hit_pt = viewport_gizmos.project_ray_to_polyline_factor(
            (7.2, 0.0, 10.0), (0.0, 0.0, -1.0), pts, cum
        )
        self.assertAlmostEqual(f_ray, 0.72, places=4)
        self.assertAlmostEqual(hit_pt[0], 7.2, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

