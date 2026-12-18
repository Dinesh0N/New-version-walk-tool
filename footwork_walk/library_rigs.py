# SPDX-License-Identifier: GPL-3.0-or-later
"""Linked rig & Library Override conversion helpers for Blender 5.0–5.3."""

from __future__ import annotations

from typing import Optional

import bpy
from mathutils import Matrix, Vector

from . import compat, rig_analyzer


_RIGIFY_OVERRIDE_PROPS = (
    "IK_FK",
    "IK_Stretch",
    "IK_parent",
    "pole_vector",
    "pole_parent",
    "FK_limb_follow",
    "neck_follow",
    "head_follow",
    "torso_parent",
    "rubber_tweak",
    "mouth_lock",
    "eyes_follow",
)

_DYNAMIC_OVERRIDE_KEYWORDS = (
    "ik",
    "fk",
    "stretch",
    "parent",
    "follow",
    "pole",
    "switch",
    "hinge",
    "isolate",
    "lock",
    "tweak",
    "snap",
    "blend",
    "aim",
    "roll",
)


def find_armature_in_collection(
    collection: Optional[bpy.types.Collection],
) -> Optional[bpy.types.Object]:
    """Return the primary Rigify or largest armature inside ``collection`` hierarchy."""
    if collection is None:
        return None
    arms = [o for o in collection.all_objects if o.type == "ARMATURE"]
    if not arms:
        return None
    for a in arms:
        if rig_analyzer.is_rigify_rig(a):
            return a
    arms.sort(key=lambda o: len(o.data.bones) if o.data is not None else 0, reverse=True)
    return arms[0]


def find_armature_in_linked_instance(
    obj: Optional[bpy.types.Object],
) -> Optional[bpy.types.Object]:
    """Return the armature referenced inside a Collection Instance Empty."""
    if obj is None or obj.type != "EMPTY":
        return None
    if getattr(obj, "instance_type", "") != "COLLECTION" or obj.instance_collection is None:
        return None
    return find_armature_in_collection(obj.instance_collection)


def find_armature_from_object(
    obj: Optional[bpy.types.Object],
) -> Optional[bpy.types.Object]:
    """Resolve an Armature from an Armature, Collection Instance, deformed Mesh, or child object."""
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj
    if obj.type == "EMPTY" and getattr(obj, "instance_type", "") == "COLLECTION":
        return find_armature_in_collection(obj.instance_collection)

    # 1. Check ARMATURE modifiers (most common when user selects character mesh)
    for mod in getattr(obj, "modifiers", ()):
        if getattr(mod, "type", "") == "ARMATURE":
            mod_arm = getattr(mod, "object", None)
            if mod_arm is not None and mod_arm.type == "ARMATURE":
                return mod_arm

    # 2. Walk parent hierarchy up to 8 levels
    cur = getattr(obj, "parent", None)
    depth = 0
    while cur is not None and depth < 8:
        if cur.type == "ARMATURE":
            return cur
        if cur.type == "EMPTY" and getattr(cur, "instance_type", "") == "COLLECTION":
            arm = find_armature_in_collection(cur.instance_collection)
            if arm is not None:
                return arm
        cur = getattr(cur, "parent", None)
        depth += 1

    return None


def inspect_rig_link_status(obj: Optional[bpy.types.Object]) -> dict:
    """Inspect whether ``obj`` is local, linked instance, linked armature, override, or deformed mesh."""
    if obj is None:
        return {
            "kind": "UNSUPPORTED",
            "armature": None,
            "source_object": None,
            "resolved_from_mesh": False,
            "library_filepath": "",
            "needs_override": False,
            "is_linked_instance": False,
            "is_linked_armature": False,
            "is_override": False,
            "has_linked_action": False,
            "label": "No Object Selected",
        }

    if obj.type == "EMPTY" and getattr(obj, "instance_type", "") == "COLLECTION":
        lcol = obj.instance_collection
        arm = find_armature_in_collection(lcol)
        if arm is not None:
            lib_fp = ""
            if lcol.library is not None:
                lib_fp = lcol.library.filepath
            elif arm.library is not None:
                lib_fp = arm.library.filepath
            ad = getattr(arm, "animation_data", None)
            has_linked_act = bool(
                ad is not None and ad.action is not None and getattr(ad.action, "library", None) is not None
            )
            return {
                "kind": "LINKED_INSTANCE",
                "armature": arm,
                "source_object": obj,
                "resolved_from_mesh": False,
                "library_filepath": lib_fp,
                "needs_override": True,
                "is_linked_instance": True,
                "is_linked_armature": False,
                "is_override": False,
                "has_linked_action": has_linked_act,
                "label": f"Linked Collection ({lcol.name})",
            }

    resolved_from_mesh = False
    target_arm = obj
    if obj.type != "ARMATURE":
        found = find_armature_from_object(obj)
        if found is None:
            return {
                "kind": "UNSUPPORTED",
                "armature": None,
                "source_object": obj,
                "resolved_from_mesh": False,
                "library_filepath": "",
                "needs_override": False,
                "is_linked_instance": False,
                "is_linked_armature": False,
                "is_override": False,
                "has_linked_action": False,
                "label": "Not a Rig / Linked Instance",
            }
        target_arm = found
        resolved_from_mesh = obj.type == "MESH"

    ad = getattr(target_arm, "animation_data", None)
    has_linked_act = bool(
        ad is not None and ad.action is not None and getattr(ad.action, "library", None) is not None
    )
    prefix = "Mesh -> " if resolved_from_mesh else ""

    if target_arm.library is not None:
        return {
            "kind": "LINKED_ARMATURE",
            "armature": target_arm,
            "source_object": obj,
            "resolved_from_mesh": resolved_from_mesh,
            "library_filepath": target_arm.library.filepath,
            "needs_override": True,
            "is_linked_instance": False,
            "is_linked_armature": True,
            "is_override": False,
            "has_linked_action": has_linked_act,
            "label": f"{prefix}Linked Armature ({target_arm.library.name})",
        }
    ov = getattr(target_arm, "override_library", None)
    if ov is not None:
        lib_fp = ov.reference.library.filepath if (ov.reference and ov.reference.library) else ""
        if getattr(ov, "is_system_override", False):
            return {
                "kind": "SYSTEM_OVERRIDE",
                "armature": target_arm,
                "source_object": obj,
                "resolved_from_mesh": resolved_from_mesh,
                "library_filepath": lib_fp,
                "needs_override": True,
                "is_linked_instance": False,
                "is_linked_armature": False,
                "is_override": True,
                "has_linked_action": has_linked_act,
                "label": f"{prefix}System Override Armature",
            }
        return {
            "kind": "EDITABLE_OVERRIDE",
            "armature": target_arm,
            "source_object": obj,
            "resolved_from_mesh": resolved_from_mesh,
            "library_filepath": lib_fp,
            "needs_override": False,
            "is_linked_instance": False,
            "is_linked_armature": False,
            "is_override": True,
            "has_linked_action": has_linked_act,
            "label": f"{prefix}Library Override Rig (Editable)",
        }
    return {
        "kind": "LOCAL_ARMATURE",
        "armature": target_arm,
        "source_object": obj,
        "resolved_from_mesh": resolved_from_mesh,
        "library_filepath": "",
        "needs_override": False,
        "is_linked_instance": False,
        "is_linked_armature": False,
        "is_override": False,
        "has_linked_action": has_linked_act,
        "label": f"{prefix}Local Armature",
    }


def _clear_system_override_flag(id_block) -> None:
    if id_block is None:
        return
    ov = getattr(id_block, "override_library", None)
    if ov is not None:
        try:
            ov.is_system_override = False
        except Exception:
            pass
    for ch in getattr(id_block, "children", ()):
        _clear_system_override_flag(ch)


def _is_rig_control_custom_prop(key: str) -> bool:
    if not key or key.startswith("_"):
        return False
    if key in _RIGIFY_OVERRIDE_PROPS:
        return True
    low = key.lower()
    return any(tok in low for tok in _DYNAMIC_OVERRIDE_KEYWORDS)


def ensure_rigify_props_overridable(arm_obj: Optional[bpy.types.Object]) -> int:
    """Unlock Rigify & general rig FK/IK/stretch/follow custom properties and anim data on overrides.

    Returns the number of custom properties unlocked.
    """
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return 0
    ov = getattr(arm_obj, "override_library", None)
    if ov is None:
        return 0

    _clear_system_override_flag(arm_obj)
    if getattr(arm_obj, "data", None) is not None:
        _clear_system_override_flag(arm_obj.data)
    if getattr(ov, "hierarchy_root", None) is not None:
        _clear_system_override_flag(ov.hierarchy_root)

    for col in getattr(arm_obj, "users_collection", ()):
        col_ov = getattr(col, "override_library", None)
        if col_ov is not None:
            try:
                col_ov.is_system_override = False
            except Exception:
                pass

    # Ensure animation_data properties are overridable so live actions & NLA tracks work seamlessly
    try:
        ad = arm_obj.animation_data_create()
        for anim_prop in ("action", "use_nla", "action_blend_type", "action_influence"):
            try:
                ad.property_overridable_library_set(anim_prop, True)
            except Exception:
                pass
    except Exception:
        pass

    unlocked = 0
    pose = getattr(arm_obj, "pose", None)
    pbs = getattr(pose, "bones", None) if pose is not None else None
    if pbs is None:
        return 0

    for pb in pbs:
        try:
            prop_keys = list(pb.keys())
        except Exception:
            prop_keys = []
        for prop_key in prop_keys:
            if not _is_rig_control_custom_prop(prop_key):
                continue
            try:
                val = pb[prop_key]
            except Exception:
                continue
            if not isinstance(val, (int, float, bool)):
                continue
            try:
                pb.property_overridable_library_set(f'["{prop_key}"]', True)
                unlocked += 1
            except Exception:
                pass
    return unlocked


def localize_linked_action(
    arm_obj: Optional[bpy.types.Object],
    action: Optional[bpy.types.Action],
    new_name: Optional[str] = None,
) -> Optional[bpy.types.Action]:
    """Copy a linked read-only Action into a local editable Blender 5.x slotted Action."""
    if arm_obj is None or action is None:
        return action
    if getattr(action, "library", None) is None:
        return action

    base_name = new_name or f"FW_Local_{action.name}"
    local_act = None
    try:
        local_act = action.copy()
        local_act.name = base_name
        local_act.use_fake_user = True
    except Exception:
        local_act = None

    if local_act is not None and getattr(local_act, "library", None) is None:
        slot = compat.find_object_slot(local_act, arm_obj)
        if slot is None:
            slot = compat.get_or_create_object_slot(local_act, arm_obj)
        compat.ensure_channelbag(local_act, slot)
        return local_act

    # Fallback: manual slotted F-curve copy
    src_slot = compat.find_object_slot(action, arm_obj)
    src_bag = compat.get_channelbag(action, src_slot)
    dst_act, dst_slot, dst_bag = compat.ensure_object_action(
        arm_obj, base_name, clear_existing=True, bind_to_object=False
    )
    if src_bag is not None:
        for fc in src_bag.fcurves:
            kps = fc.keyframe_points
            if not kps:
                continue
            frames = [float(kp.co[0]) for kp in kps]
            vals = [float(kp.co[1]) for kp in kps]
            grp = fc.group.name if getattr(fc, "group", None) is not None else ""
            compat.write_fcurve_samples(
                dst_bag,
                fc.data_path,
                fc.array_index,
                frames,
                vals,
                group_name=grp,
                interpolation=kps[0].interpolation if kps else "LINEAR",
            )
    return dst_act


def resync_override_rig(
    context: bpy.types.Context,
    arm_obj: Optional[bpy.types.Object],
) -> tuple[bool, str]:
    """Resync an overridden rig hierarchy against its source library and re-unlock controls."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return False, "No armature selected."
    ov = getattr(arm_obj, "override_library", None)
    if ov is None:
        return False, f"'{arm_obj.name}' is already a local armature."

    resynced = False
    root_id = getattr(ov, "hierarchy_root", None) or arm_obj
    root_ov = getattr(root_id, "override_library", None) or ov
    for method_name in ("resync",):
        fn = getattr(root_ov, method_name, None)
        if callable(fn):
            try:
                fn(context.scene, context.view_layer)
                resynced = True
                break
            except Exception:
                pass

    unlocked = ensure_rigify_props_overridable(arm_obj)
    try:
        context.view_layer.update()
    except Exception:
        pass

    if resynced:
        return True, f"Resynced override '{arm_obj.name}' and unlocked {unlocked} rig properties."
    return True, f"Unlocked {unlocked} override rig properties on '{arm_obj.name}'."


def _select_only_object(context: bpy.types.Context, obj: bpy.types.Object) -> None:
    compat.safe_select_objects(context, obj, (obj,))


def ensure_editable_armature(
    context: bpy.types.Context,
    obj: Optional[bpy.types.Object],
) -> Optional[bpy.types.Object]:
    """Ensure ``obj`` resolves to an editable local or Library Override Armature."""
    if obj is None:
        return None
    status = inspect_rig_link_status(obj)
    kind = status["kind"]
    target_arm = status["armature"]

    if kind == "LOCAL_ARMATURE":
        if status.get("resolved_from_mesh") and target_arm is not None:
            _select_only_object(context, target_arm)
        return target_arm

    if kind in ("SYSTEM_OVERRIDE", "EDITABLE_OVERRIDE"):
        ensure_rigify_props_overridable(target_arm)
        if target_arm is not None:
            _select_only_object(context, target_arm)
        return target_arm

    scene = context.scene
    view_layer = context.view_layer

    if kind == "LINKED_INSTANCE":
        lcol = obj.instance_collection
        if lcol is None:
            return None
        orig_lib_arm = find_armature_in_collection(lcol)
        orig_lib_mw = orig_lib_arm.matrix_world.copy() if orig_lib_arm is not None else Matrix.Identity(4)
        inst_offset = Vector(getattr(lcol, "instance_offset", (0.0, 0.0, 0.0)))
        inst_xf = obj.matrix_world.copy() @ Matrix.Translation(-inst_offset)
        before_ov_cols = {
            c.name for c in bpy.data.collections if getattr(c, "override_library", None) is not None
        }

        ov_col = None
        try:
            ov_col = lcol.override_hierarchy_create(
                scene,
                view_layer,
                reference=obj,
                do_fully_editable=True,
            )
        except TypeError:
            ov_col = lcol.override_hierarchy_create(scene, view_layer, reference=obj)

        if ov_col is None or not isinstance(ov_col, bpy.types.Collection):
            for c in bpy.data.collections:
                if (
                    c.name not in before_ov_cols
                    and getattr(c, "override_library", None) is not None
                    and c.override_library.reference == lcol
                ):
                    ov_col = c
                    break

        if ov_col is None:
            return None

        col_objs = list(ov_col.all_objects)
        col_obj_set = set(col_objs)
        for o in col_objs:
            _clear_system_override_flag(o)
        if getattr(ov_col, "override_library", None) is not None:
            try:
                ov_col.override_library.is_system_override = False
            except Exception:
                pass

        ov_arm = find_armature_in_collection(ov_col)
        expected_arm_mw = inst_xf @ orig_lib_mw
        already_transformed = (
            ov_arm is not None
            and (ov_arm.matrix_world.translation - expected_arm_mw.translation).length < 1e-3
            and (orig_lib_mw.translation - expected_arm_mw.translation).length > 1e-3
        )
        if not already_transformed:
            for o in col_objs:
                if o.parent is None or o.parent not in col_obj_set:
                    try:
                        o.matrix_world = inst_xf @ o.matrix_world
                    except Exception:
                        pass

        try:
            bpy.data.objects.remove(obj, do_unlink=True)
        except Exception:
            for uc in list(obj.users_collection):
                try:
                    uc.objects.unlink(obj)
                except Exception:
                    pass

        if ov_arm is None:
            return None

        ensure_rigify_props_overridable(ov_arm)
        try:
            view_layer.update()
        except Exception:
            pass
        _select_only_object(context, ov_arm)
        return ov_arm

    if kind == "LINKED_ARMATURE":
        src_arm = target_arm
        if src_arm is None:
            return None
        orig_mw = src_arm.matrix_world.copy()
        orig_cols = list(src_arm.users_collection)
        before_ov_arms = {
            o.name
            for o in bpy.data.objects
            if o.type == "ARMATURE" and getattr(o, "override_library", None) is not None
        }

        ov_arm = None
        try:
            ov_arm = src_arm.override_hierarchy_create(
                scene,
                view_layer,
                do_fully_editable=True,
            )
        except TypeError:
            ov_arm = src_arm.override_hierarchy_create(scene, view_layer)

        if ov_arm is None or ov_arm.type != "ARMATURE":
            for o in bpy.data.objects:
                if (
                    o.name not in before_ov_arms
                    and o.type == "ARMATURE"
                    and getattr(o, "override_library", None) is not None
                    and o.override_library.reference == src_arm
                ):
                    ov_arm = o
                    break

        if ov_arm is None:
            return None

        _clear_system_override_flag(ov_arm)
        try:
            ov_arm.matrix_world = orig_mw
        except Exception:
            pass

        for c in orig_cols:
            if src_arm.name in c.objects:
                try:
                    c.objects.unlink(src_arm)
                except Exception:
                    pass

        ensure_rigify_props_overridable(ov_arm)
        try:
            view_layer.update()
        except Exception:
            pass
        _select_only_object(context, ov_arm)
        return ov_arm

    return None
