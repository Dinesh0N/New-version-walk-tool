# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.3 PropertyGroups and AddonPreferences for FootWork Walk Path."""

from __future__ import annotations

import bpy


def _poll_armature(self, obj: bpy.types.Object) -> bool:
    return obj.type == "ARMATURE"


def _poll_curve(self, obj: bpy.types.Object) -> bool:
    return obj.type == "CURVE"


def _poll_mesh(self, obj: bpy.types.Object) -> bool:
    return obj.type == "MESH"


def _on_live_param_changed(self, context: bpy.types.Context) -> None:
    if not getattr(self, "live_update", False):
        return
    if self.armature_object is None or self.path_object is None or self.source_action is None:
        return
    from . import live_handlers

    if live_handlers.is_solving():
        return
    scene = context.scene if context is not None else bpy.context.scene
    if scene is not None:
        live_handlers.schedule_or_solve_setup(scene, self)


def _on_gait_param_changed(self, context: bpy.types.Context) -> None:
    if not getattr(self, "live_update", False):
        return
    if self.armature_object is None or self.path_object is None:
        return
    from . import live_handlers

    if live_handlers.is_solving():
        return
    scene = context.scene if context is not None else bpy.context.scene
    if scene is not None:
        live_handlers.schedule_or_solve_setup(scene, self, regen_gait=True)


def _on_rig_mapping_changed(self, context: bpy.types.Context) -> None:
    if self.armature_object is not None:
        from . import footwork_solver

        footwork_solver.invalidate_cycle_cache(self.armature_object.name)
    _on_live_param_changed(self, context)


def _on_live_toggle_changed(self, context: bpy.types.Context) -> None:
    if getattr(self, "live_update", False):
        _on_live_param_changed(self, context)


def _on_overlay_toggle_changed(self, context: bpy.types.Context) -> None:
    from . import live_handlers

    live_handlers.tag_view3d_redraw()


def _on_trajectory_toggle_changed(self, context: bpy.types.Context) -> None:
    from . import footwork_solver, live_handlers

    if getattr(self, "show_foot_trajectories", False) and self.armature_object is not None:
        if not footwork_solver.get_overlay_trajectories(self.armature_object.name):
            _on_live_param_changed(self, context)
            return
    live_handlers.tag_view3d_redraw()


class FootWorkFootSlot(bpy.types.PropertyGroup):
    """Single foot/hoof/paw IK target bone slot."""

    bone_name: bpy.props.StringProperty(
        name="Bone",
        description="Name of the IK foot/hoof/paw bone on the armature",
        default="",
    )


GAIT_EVENT_ITEMS = [
    ("BIPED_WALK", "Walk", "Natural walk"),
    ("BIPED_STROLL", "Stroll", "Relaxed casual slow walk"),
    ("HUMAN_STRUT", "Strut", "Confident strut with strong hip twist and arm swing"),
    ("BIPED_CATWALK", "Catwalk", "Runway sashay with inward foot crossover and hip tilt"),
    ("BIPED_SWAGGER", "Swagger", "Heavy relaxed street swagger with bouncy groove"),
    ("BIPED_HEROIC", "Heroic", "Broad-chested heroic power walk"),
    ("BIPED_MARCH", "March", "Crisp high-knee military march"),
    ("BIPED_LIMP", "Limp", "Asymmetric injured limp gait"),
    ("BIPED_TIRED", "Tired", "Heavy slumped low-lift exhausted walk"),
    ("BIPED_ELDERLY", "Elderly", "Short cautious stooped elderly shuffle"),
    ("BIPED_ZOMBIE", "Zombie", "Shambling asymmetric horror walk with raised stiff arms"),
    ("BIPED_SKIP", "Skip / Hop", "Playful energetic bouncy skipping gait"),
    ("BIPED_JOG", "Jog", "Rhythmic mid-speed light jog"),
    ("BIPED_RUN", "Run", "Run with flight phase"),
    ("BIPED_SPRINT", "Sprint", "Fast athletic forward-leaning sprint"),
    ("BIPED_SNEAK", "Sneak", "Low careful sneak"),
    ("BIPED_CROUCH_WALK", "Crouch Walk", "Tactical low-profile combat crouch walk"),
    ("BIPED_IDLE_BREATHE", "Idle Breathe", "Standing idle breathing and subtle weight shift"),
    ("QUAD_WALK", "Quad Walk", "Quadruped 4-beat walk"),
    ("QUAD_PACE", "Quad Pace", "Quadruped 2-beat lateral amble/pace"),
    ("QUAD_TROT", "Quad Trot", "Quadruped diagonal trot"),
    ("QUAD_CANTER", "Quad Canter", "Quadruped 3-beat asymmetrical canter"),
    ("QUAD_GALLOP", "Quad Gallop", "Quadruped fast 4-beat suspension gallop"),
    ("QUAD_BOUND", "Quad Bound", "Quadruped energetic 2-beat bounding leap"),
    ("MULTI_ALT", "Creature Alternating", "Multi-legged alternating gait"),
    ("CUSTOM_ACTION", "Custom Action", "Blend into a user-authored in-place cycle action"),
]

FACING_ITEMS = [
    ("FORWARD", "Forward", "Face along the path direction"),
    ("BACKWARD", "Backward", "Walk backwards along the path"),
    ("STRAFE_LEFT", "Strafe Left", "Side-step to the character's left along the path"),
    ("STRAFE_RIGHT", "Strafe Right", "Side-step to the character's right along the path"),
    ("CUSTOM", "Custom Angle", "Body yaw offset relative to the path direction"),
]


def facing_mode_to_degrees(mode: str, custom_deg: float) -> float:
    """Convert a facing mode into a body yaw offset (degrees, CCW from travel direction)."""
    if mode == "BACKWARD":
        return 180.0
    if mode == "STRAFE_LEFT":
        # Travel goes to the character's left => body faces 90 deg clockwise of travel
        return -90.0
    if mode == "STRAFE_RIGHT":
        return 90.0
    if mode == "CUSTOM":
        return float(custom_deg)
    return 0.0


def _owner_setup_of_event(event) -> "FootWorkRigSetup | None":
    try:
        path = event.path_from_id()
        owner_path = path.rsplit(".path_events", 1)[0]
        return event.id_data.path_resolve(owner_path)
    except Exception:
        return None


def _on_event_changed(self, context: bpy.types.Context) -> None:
    setup = _owner_setup_of_event(self)
    if setup is not None:
        _on_live_param_changed(setup, context)


class FootWorkPathEvent(bpy.types.PropertyGroup):
    """Pause / speed / gait / facing marker placed at a position along the walk path."""

    label: bpy.props.StringProperty(name="Label", default="")
    enabled: bpy.props.BoolProperty(name="Enabled", default=True, update=_on_event_changed)
    event_type: bpy.props.EnumProperty(
        name="Type",
        items=[
            ("PAUSE", "Pause & Idle", "Decelerate, stop and stand for a number of frames, then walk on"),
            ("SPEED", "Speed Change", "Change travel speed from this point on (smoothly blended)"),
            ("GAIT", "Gait Change", "Blend into another gait (walk/run/sneak/custom) from this point on"),
            ("FACING", "Facing Change", "Walk backwards / strafe / custom body angle from this point on"),
            ("JUMP", "Jump / Gap", "Ballistic jump arc with takeoff crouch, mid-air tuck, and landing squash"),
        ],
        default="PAUSE",
        update=_on_event_changed,
    )
    path_factor: bpy.props.FloatProperty(
        name="Position",
        description="Position along the path (0 = start, 1 = end)",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_event_changed,
    )
    pause_frames: bpy.props.IntProperty(
        name="Pause Frames",
        description="Frames to stand still at this point",
        default=24,
        min=1,
        max=2000,
        update=_on_event_changed,
    )
    speed_multiplier: bpy.props.FloatProperty(
        name="Speed",
        description="Travel speed multiplier from this point on",
        default=0.6,
        min=0.1,
        max=4.0,
        update=_on_event_changed,
    )
    gait: bpy.props.EnumProperty(
        name="Gait",
        items=GAIT_EVENT_ITEMS,
        default="BIPED_RUN",
        update=_on_event_changed,
    )
    gait_action: bpy.props.PointerProperty(
        name="Cycle Action",
        type=bpy.types.Action,
        description="In-place cycle action to blend into (Custom Action gait)",
        update=_on_event_changed,
    )
    facing_mode: bpy.props.EnumProperty(
        name="Facing",
        items=FACING_ITEMS,
        default="BACKWARD",
        update=_on_event_changed,
    )
    facing_angle: bpy.props.FloatProperty(
        name="Angle (°)",
        description="Custom body yaw offset in degrees (CCW from travel direction)",
        default=45.0,
        min=-360.0,
        max=360.0,
        update=_on_event_changed,
    )
    blend_distance: bpy.props.FloatProperty(
        name="Blend Distance",
        description="Distance over which speed / gait / facing transitions blend",
        default=1.0,
        min=0.05,
        max=50.0,
        unit="LENGTH",
        update=_on_event_changed,
    )
    jump_height: bpy.props.FloatProperty(
        name="Jump Height",
        description="Peak vertical arc height above the path/ground during the jump",
        default=0.75,
        min=0.1,
        max=6.0,
        unit="LENGTH",
        update=_on_event_changed,
    )
    jump_distance: bpy.props.FloatProperty(
        name="Jump Span",
        description="Horizontal path distance crossed while airborne",
        default=1.6,
        min=0.2,
        max=15.0,
        unit="LENGTH",
        update=_on_event_changed,
    )
    jump_anticipation_frames: bpy.props.IntProperty(
        name="Takeoff Crouch (f)",
        description="Frames of anticipation crouch before launch (feet remain planted)",
        default=6,
        min=0,
        max=30,
        update=_on_event_changed,
    )
    jump_landing_frames: bpy.props.IntProperty(
        name="Landing Squash (f)",
        description="Frames of impact compression and recovery after touchdown",
        default=8,
        min=0,
        max=30,
        update=_on_event_changed,
    )
    jump_tuck: bpy.props.FloatProperty(
        name="Mid-Air Tuck",
        description="How much legs/feet tuck up toward the pelvis at the jump apex",
        default=0.45,
        min=0.0,
        max=1.5,
        update=_on_event_changed,
    )


class FootWorkRigSetup(bpy.types.PropertyGroup):
    """Per-character FootWork walk path configuration."""

    setup_label: bpy.props.StringProperty(
        name="Setup Label",
        description="Display label for this rig setup",
        default="Character Walk",
    )
    armature_object: bpy.props.PointerProperty(
        name="Armature",
        type=bpy.types.Object,
        poll=_poll_armature,
    )
    path_object: bpy.props.PointerProperty(
        name="Path Curve",
        type=bpy.types.Object,
        poll=_poll_curve,
        update=_on_live_param_changed,
    )
    ground_object: bpy.props.PointerProperty(
        name="Ground Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        update=_on_live_param_changed,
    )
    source_action: bpy.props.PointerProperty(
        name="Source Walk Action",
        type=bpy.types.Action,
        description="Original walk cycle action preserved non-destructively",
        update=_on_live_param_changed,
    )
    solved_action: bpy.props.PointerProperty(
        name="Solved Walk Action",
        type=bpy.types.Action,
        description="Generated path-following walk action",
    )

    root_bone: bpy.props.StringProperty(
        name="Root Bone",
        description="Master root or hips bone moved along the path",
        default="",
        update=_on_rig_mapping_changed,
    )
    pelvis_bone: bpy.props.StringProperty(
        name="Pelvis / Torso",
        description="Optional pelvis/torso bone for hip bob, sway, and reach checking",
        default="",
        update=_on_rig_mapping_changed,
    )
    spine_bone: bpy.props.StringProperty(
        name="Spine / Chest",
        description="Optional chest or upper-spine bone for live lean, roll, twist, and breathing",
        default="",
        update=_on_live_param_changed,
    )
    neck_bone: bpy.props.StringProperty(
        name="Neck",
        description="Optional neck bone for live stabilization and look-at distribution",
        default="",
        update=_on_live_param_changed,
    )
    head_bone: bpy.props.StringProperty(
        name="Head",
        description="Optional head bone for live pitch, yaw, tilt, and stabilization",
        default="",
        update=_on_live_param_changed,
    )
    shoulder_l_bone: bpy.props.StringProperty(
        name="Shoulder L",
        description="Optional left shoulder/clavicle bone for live shrug and breathing",
        default="",
        update=_on_live_param_changed,
    )
    shoulder_r_bone: bpy.props.StringProperty(
        name="Shoulder R",
        description="Optional right shoulder/clavicle bone for live shrug and breathing",
        default="",
        update=_on_live_param_changed,
    )
    arm_l_bone: bpy.props.StringProperty(
        name="Arm / Hand L",
        description="Optional left upper arm or hand IK control for live arm swing scaling",
        default="",
        update=_on_live_param_changed,
    )
    arm_r_bone: bpy.props.StringProperty(
        name="Arm / Hand R",
        description="Optional right upper arm or hand IK control for live arm swing scaling",
        default="",
        update=_on_live_param_changed,
    )
    pole_l_bone: bpy.props.StringProperty(
        name="Knee Pole L",
        description="Optional left knee IK pole target for live knee spread adjustment",
        default="",
        update=_on_live_param_changed,
    )
    pole_r_bone: bpy.props.StringProperty(
        name="Knee Pole R",
        description="Optional right knee IK pole target for live knee spread adjustment",
        default="",
        update=_on_live_param_changed,
    )
    foot_bones: bpy.props.CollectionProperty(
        name="Feet / Hooves",
        type=FootWorkFootSlot,
    )
    active_foot_index: bpy.props.IntProperty(
        name="Active Foot Index",
        default=0,
        min=0,
    )

    forward_axis: bpy.props.EnumProperty(
        name="Forward Axis",
        description="Local armature horizontal axis the character faces in rest pose",
        items=[
            ("AUTO", "Auto Detect", "Automatically infer character forward axis"),
            ("-Y", "-Y (Blender Front)", "Character faces -Y in Armature space"),
            ("+Y", "+Y", "Character faces +Y in Armature space"),
            ("-X", "-X", "Character faces -X in Armature space"),
            ("+X", "+X", "Character faces +X in Armature space"),
        ],
        default="AUTO",
        update=_on_live_param_changed,
    )

    # Procedural gait settings
    gait_preset: bpy.props.EnumProperty(
        name="Gait Preset",
        description="Animation style used when generating a walk, run, idle, or creature cycle",
        items=[
            ("AUTO", "Auto (2=Human/Biped, 4=Horse)", "Pick gait automatically from rig and foot count"),
            ("BIPED_WALK", "Human Natural Walk", "Two-legged alternating walk cycle"),
            ("BIPED_STROLL", "Human Relaxed Stroll", "Slow, relaxed casual walk"),
            ("HUMAN_STRUT", "Human Confident Strut", "Expressive hip-twist and strong arm swing walk"),
            ("BIPED_CATWALK", "Human Runway Catwalk", "Runway sashay with inward foot crossover and strong hip tilt"),
            ("BIPED_SWAGGER", "Human Street Swagger", "Cool relaxed heavy bounce walk with wide groove"),
            ("BIPED_HEROIC", "Human Heroic Power Walk", "Broad-chested commanding armored/heroic stride"),
            ("BIPED_MARCH", "Human Crisp March", "Upright rhythmic march with higher knee lift"),
            ("BIPED_LIMP", "Human Injured Limp", "Asymmetric limp with favored leg and hip dip"),
            ("BIPED_TIRED", "Human Tired Walk", "Heavy slumped low-energy shuffling walk"),
            ("BIPED_ELDERLY", "Human Elderly Shuffle", "Short cautious stooped walk with gentle low steps"),
            ("BIPED_ZOMBIE", "Human Shambling Zombie", "Asymmetric dragging horror walk with stiff raised arms"),
            ("BIPED_SKIP", "Human Playful Skip", "Joyful energetic bouncy skipping/hopping stride"),
            ("BIPED_JOG", "Human Rhythmic Jog", "Light steady mid-speed jog between walk and run"),
            ("BIPED_RUN", "Human / Biped Run", "Two-legged run with flight phase"),
            ("BIPED_SPRINT", "Human Athletic Sprint", "Fast explosive forward-leaning sprint"),
            ("BIPED_SNEAK", "Human / Biped Sneak", "Low-crouch long-stance careful walk"),
            ("BIPED_CROUCH_WALK", "Human Tactical Crouch Walk", "Deep combat crouch with steady low head and guarded arms"),
            ("BIPED_IDLE_BREATHE", "Standing Idle Breathing", "In-place standing idle with chest breathing and weight shift"),
            ("QUAD_WALK", "Horse / Quadruped Walk (4-Beat)", "RL -> FL -> RR -> FR 4-beat walk"),
            ("QUAD_PACE", "Quadruped Pace / Amble (2-Beat)", "Lateral-pair 2-beat pace (FL+RL vs FR+RR)"),
            ("QUAD_TROT", "Horse / Quadruped Trot (2-Beat)", "Diagonal pair 2-beat trot"),
            ("QUAD_CANTER", "Horse / Quadruped Canter (3-Beat)", "Asymmetrical 3-beat bounding canter"),
            ("QUAD_GALLOP", "Horse / Quadruped Gallop (4-Beat)", "High-speed 4-beat suspension gallop"),
            ("QUAD_BOUND", "Quadruped Bounding Leap (2-Beat)", "Front-pair vs rear-pair energetic leaping bound"),
            ("MULTI_ALT", "Creature Alternating", "Multi-legged alternating tripod/wave gait"),
        ],
        default="AUTO",
        update=_on_gait_param_changed,
    )
    cycle_frames: bpy.props.IntProperty(
        name="Cycle Length",
        description="Frames per single walk cycle",
        default=24,
        min=8,
        max=240,
        update=_on_gait_param_changed,
    )
    stride_length: bpy.props.FloatProperty(
        name="Stride Length",
        description="Foot forward-to-back stride span in meters",
        default=0.70,
        min=0.05,
        max=10.0,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )
    step_height: bpy.props.FloatProperty(
        name="Step Height",
        description="Maximum swing foot lift above ground in meters",
        default=0.13,
        min=0.01,
        max=3.0,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )
    hip_bob: bpy.props.FloatProperty(
        name="Hip Bob",
        description="Vertical pelvis oscillation amplitude",
        default=0.03,
        min=0.0,
        max=0.5,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )
    hip_sway: bpy.props.FloatProperty(
        name="Hip Sway",
        description="Lateral weight-shift oscillation amplitude",
        default=0.025,
        min=0.0,
        max=0.5,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )

    # Rigify Human biomechanics tuning
    rigify_arm_mode: bpy.props.EnumProperty(
        name="Rigify Arm Mode",
        description="How arms are driven when generating a Rigify Human walk cycle",
        items=[
            ("FK_SWING", "FK Natural Arm Swing", "Switch arms to FK, lower from A-pose, and swing naturally"),
            ("IK_SWING", "IK Hand Swing", "Keep arms in IK and swing hand_ik beside hips"),
            ("KEEP", "Keep Existing Arms", "Do not modify arm pose or IK/FK switches"),
        ],
        default="FK_SWING",
        update=_on_gait_param_changed,
    )
    rigify_disable_ik_stretch: bpy.props.BoolProperty(
        name="Disable Leg IK Stretch",
        description="Set IK_Stretch = 0.0 on Rigify legs to prevent rubber-hose leg stretching",
        default=True,
        update=_on_gait_param_changed,
    )
    arm_swing_amount: bpy.props.FloatProperty(
        name="Arm Swing",
        description="Multiplier on natural opposing arm swing amplitude",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_gait_param_changed,
    )
    arm_spread_deg: bpy.props.FloatProperty(
        name="Arm Relax Angle",
        description="Outward angle of relaxed arms beside the body in degrees",
        default=9.0,
        min=2.0,
        max=35.0,
        update=_on_gait_param_changed,
    )
    foot_roll_amount: bpy.props.FloatProperty(
        name="Heel-Toe Roll",
        description="Multiplier on Rigify foot_heel_ik heel-strike and push-off rocker",
        default=1.0,
        min=0.0,
        max=2.0,
        update=_on_gait_param_changed,
    )
    torso_lean_deg: bpy.props.FloatProperty(
        name="Forward Lean (°)",
        description="Forward torso pitch angle during natural walking",
        default=2.5,
        min=-15.0,
        max=30.0,
        update=_on_gait_param_changed,
    )
    step_width_offset: bpy.props.FloatProperty(
        name="Step Width Offset",
        description="Lateral stance widening/narrowing offset for feet",
        default=0.0,
        min=-0.25,
        max=0.40,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )
    toe_out_deg: bpy.props.FloatProperty(
        name="Toe Out Angle (°)",
        description="Natural outward foot yaw angle in degrees",
        default=5.0,
        min=-15.0,
        max=25.0,
        update=_on_gait_param_changed,
    )
    hip_twist_amount: bpy.props.FloatProperty(
        name="Hip Twist",
        description="Multiplier on pelvic yaw counter-rotation during walking",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_gait_param_changed,
    )
    chest_twist_amount: bpy.props.FloatProperty(
        name="Chest Counter-Twist",
        description="Multiplier on upper torso/chest counter-rotation against hips",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_gait_param_changed,
    )
    elbow_bend_deg: bpy.props.FloatProperty(
        name="Elbow Bend (°)",
        description="Base elbow flexion angle during arm swing",
        default=15.0,
        min=0.0,
        max=85.0,
        update=_on_gait_param_changed,
    )

    # Real-time post-solve walk adjustments (work live on procedural AND custom/linked actions)
    foot_z_offset: bpy.props.FloatProperty(
        name="Sole / Ground Z Offset",
        description="Live vertical offset for shoe/sole/hoof thickness above ground",
        default=0.0,
        min=-0.30,
        max=0.30,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    hip_height_offset: bpy.props.FloatProperty(
        name="Hip Height Offset",
        description="Live crouch/elevation adjustment applied to root/pelvis height",
        default=0.0,
        min=-0.40,
        max=0.40,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    stride_scale_live: bpy.props.FloatProperty(
        name="Live Stride Multiplier",
        description="Real-time stride length scaling for any procedural, custom, or linked cycle",
        default=1.0,
        min=0.4,
        max=2.0,
        update=_on_live_param_changed,
    )
    step_height_scale_live: bpy.props.FloatProperty(
        name="Live Step Lift Scale",
        description="Real-time swing foot lift multiplier for any procedural, custom, or linked cycle",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_live_param_changed,
    )
    gait_asymmetry: bpy.props.FloatProperty(
        name="Limp / Asymmetry",
        description="Real-time left-right timing and hip-dip asymmetry (- = favor Left, + = favor Right)",
        default=0.0,
        min=-0.5,
        max=0.5,
        update=_on_live_param_changed,
    )
    organic_noise: bpy.props.FloatProperty(
        name="Organic Variation",
        description="Subtle deterministic micro-variation in step placement and pelvis motion",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    organic_seed: bpy.props.IntProperty(
        name="Variation Seed",
        description="Random seed for deterministic organic walk variation",
        default=1,
        min=0,
        max=9999,
        update=_on_live_param_changed,
    )
    treadmill_preview: bpy.props.BoolProperty(
        name="In-Place Treadmill Preview",
        description="Keep character walking in place at origin to tune cadence and style live",
        default=False,
        update=_on_live_param_changed,
    )

    # Real-time rig bone posture & secondary-motion controls (work on procedural, Rigify & custom rigs)
    hip_bob_scale_live: bpy.props.FloatProperty(
        name="Live Hip Bob Scale",
        description="Real-time multiplier on vertical pelvis bob oscillation",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_live_param_changed,
    )
    hip_sway_scale_live: bpy.props.FloatProperty(
        name="Live Hip Sway Scale",
        description="Real-time multiplier on lateral pelvis weight shift",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_live_param_changed,
    )
    spine_pitch_offset_deg: bpy.props.FloatProperty(
        name="Spine Lean (°)",
        description="Live forward/backward torso & chest pitch offset",
        default=0.0,
        min=-30.0,
        max=45.0,
        update=_on_live_param_changed,
    )
    spine_roll_offset_deg: bpy.props.FloatProperty(
        name="Spine Side Tilt (°)",
        description="Live lateral spine/chest tilt offset",
        default=0.0,
        min=-25.0,
        max=25.0,
        update=_on_live_param_changed,
    )
    spine_yaw_offset_deg: bpy.props.FloatProperty(
        name="Spine Twist (°)",
        description="Live upper-body yaw twist offset",
        default=0.0,
        min=-45.0,
        max=45.0,
        update=_on_live_param_changed,
    )
    head_pitch_offset_deg: bpy.props.FloatProperty(
        name="Head Pitch (°)",
        description="Live head look up/down offset",
        default=0.0,
        min=-45.0,
        max=45.0,
        update=_on_live_param_changed,
    )
    head_yaw_offset_deg: bpy.props.FloatProperty(
        name="Head Turn (°)",
        description="Live head turn left/right offset",
        default=0.0,
        min=-60.0,
        max=60.0,
        update=_on_live_param_changed,
    )
    head_tilt_offset_deg: bpy.props.FloatProperty(
        name="Head Tilt (°)",
        description="Live head side roll/tilt offset",
        default=0.0,
        min=-35.0,
        max=35.0,
        update=_on_live_param_changed,
    )
    head_stabilize: bpy.props.FloatProperty(
        name="Head Stabilization",
        description="Dampen head rotation wobble to keep gaze level during vigorous walks/runs",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    shoulder_shrug_deg: bpy.props.FloatProperty(
        name="Shoulder Shrug (°)",
        description="Live shoulder/clavicle lift (+) or drop (-) posture offset",
        default=0.0,
        min=-20.0,
        max=25.0,
        update=_on_live_param_changed,
    )
    arm_swing_scale_live: bpy.props.FloatProperty(
        name="Live Arm Swing Scale",
        description="Real-time multiplier on arm swing motion (works on procedural & custom clips)",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_live_param_changed,
    )
    wrist_relax_deg: bpy.props.FloatProperty(
        name="Wrist Relax (°)",
        description="Live wrist flex/droop angle layered on FK/IK hands",
        default=0.0,
        min=-40.0,
        max=40.0,
        update=_on_live_param_changed,
    )
    breathing_amount: bpy.props.FloatProperty(
        name="Chest Breathing",
        description="Live secondary chest & shoulder breathing motion layered onto walk or idle",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    knee_out_offset: bpy.props.FloatProperty(
        name="Knee Spread Offset",
        description="Live outward (+) or inward (-) knee pole target offset",
        default=0.0,
        min=-0.30,
        max=0.30,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    foot_roll_scale_live: bpy.props.FloatProperty(
        name="Live Foot Roll Scale",
        description="Real-time multiplier on heel-toe rocker / foot roll channels",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_live_param_changed,
    )
    foot_pitch_offset_deg: bpy.props.FloatProperty(
        name="Foot Pitch Offset (°)",
        description="Live ankle/foot pitch bias (e.g. high heels or toe-first contact)",
        default=0.0,
        min=-25.0,
        max=25.0,
        update=_on_live_param_changed,
    )

    # Clean Keyframes & Handle Types settings
    keyframe_mode: bpy.props.EnumProperty(
        name="Keyframe Mode",
        description="How solved F-curves are written for Graph Editor editing and playback",
        items=[
            (
                "DENSE_LIVE",
                "Dense Linear (Fastest Live)",
                "Write every frame with fast linear keys for lowest-latency interactive dragging",
            ),
            (
                "DENSE_BEZIER",
                "Dense + Handle Types",
                "Write every frame using the chosen interpolation and Bezier handle type",
            ),
            (
                "CLEAN_REDUCED",
                "Clean Sparse Keyframes",
                "Automatically reduce redundant keys while preserving contact plateaus and motion peaks",
            ),
            (
                "STEPPED_KEYPOSES",
                "Contact & Key Poses",
                "Keep clean animation poses at regular intervals plus exact foot contact transitions",
            ),
        ],
        default="DENSE_LIVE",
        update=_on_live_param_changed,
    )
    keyframe_interpolation: bpy.props.EnumProperty(
        name="Interpolation",
        description="Keyframe interpolation used for clean keyframes and Bezier output",
        items=[
            ("BEZIER", "Bezier (Smooth)", "Smooth spline curves with configurable tangent handles"),
            ("LINEAR", "Linear (Exact)", "Exact straight linear segments between keyframes"),
            ("CONSTANT", "Constant (Stepped)", "Stepped blocking preview between poses"),
        ],
        default="BEZIER",
        update=_on_live_param_changed,
    )
    keyframe_handle_type: bpy.props.EnumProperty(
        name="Handle Type",
        description="Bezier tangent handle type applied to generated keyframes",
        items=[
            ("AUTO_CLAMPED", "Auto Clamped (No Overshoot)", "Smooth handles clamped at peaks to prevent floor dipping"),
            ("AUTO", "Automatic (Smooth)", "Classic smooth automatic spline handles"),
            ("VECTOR", "Vector (Sharp / Crisp)", "Straight handles toward neighboring keys"),
            ("ALIGNED", "Aligned (Editable Smooth)", "Collinear smooth handles easy to tweak manually"),
            ("FREE", "Free (Independent)", "Independent left and right tangent handles"),
        ],
        default="AUTO_CLAMPED",
        update=_on_live_param_changed,
    )
    smart_contact_handles: bpy.props.BoolProperty(
        name="Smart Contact Handles",
        description="Use VECTOR handles on flat planted-foot plateaus and smooth handles on swing arcs to prevent Bezier overshoot",
        default=True,
        update=_on_live_param_changed,
    )
    clean_preserve_extrema: bpy.props.BoolProperty(
        name="Preserve Peaks & Extremes",
        description="Always keep local maxima and minima (stride peaks, lift height, hip bob) when cleaning keyframes",
        default=True,
        update=_on_live_param_changed,
    )
    keyframe_clean_tolerance: bpy.props.FloatProperty(
        name="Clean Tolerance",
        description="Simplification error threshold for Clean Keyframes (smaller = tighter accuracy, larger = fewer keys)",
        default=0.0015,
        min=0.0001,
        max=0.05,
        precision=4,
        step=0.05,
        update=_on_live_param_changed,
    )
    keyframe_pose_step: bpy.props.IntProperty(
        name="Pose Interval (Frames)",
        description="Frame interval between blocking key poses in Contact & Key Poses mode",
        default=4,
        min=2,
        max=24,
        update=_on_live_param_changed,
    )

    # Source cycle range & contact detection
    use_manual_cycle_range: bpy.props.BoolProperty(
        name="Manual Cycle Range",
        description="Override detected frame range of Source Walk Action",
        default=False,
        update=_on_live_param_changed,
    )
    cycle_start: bpy.props.IntProperty(
        name="Cycle Start",
        default=1,
        update=_on_live_param_changed,
    )
    cycle_end: bpy.props.IntProperty(
        name="Cycle End",
        default=25,
        update=_on_live_param_changed,
    )
    auto_contact_threshold: bpy.props.BoolProperty(
        name="Auto Contact Threshold",
        description="Automatically determine planted-foot height threshold from foot lift",
        default=True,
        update=_on_live_param_changed,
    )
    contact_threshold: bpy.props.FloatProperty(
        name="Contact Threshold",
        description="Max foot clearance above lowest cycle Z considered planted",
        default=0.015,
        min=0.001,
        max=0.5,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    default_speed: bpy.props.FloatProperty(
        name="Fallback Speed (m/s)",
        description="Travel speed if source action has zero stride velocity",
        default=1.2,
        min=0.05,
        max=20.0,
        update=_on_live_param_changed,
    )

    # Target timeline & path solve options
    use_scene_frame_range: bpy.props.BoolProperty(
        name="Use Scene Range",
        description="Solve across Scene Start/End frames",
        default=True,
        update=_on_live_param_changed,
    )
    frame_start: bpy.props.IntProperty(
        name="Start Frame",
        default=1,
        update=_on_live_param_changed,
    )
    frame_end: bpy.props.IntProperty(
        name="End Frame",
        default=120,
        update=_on_live_param_changed,
    )
    timing_mode: bpy.props.EnumProperty(
        name="Timing Mode",
        items=[
            (
                "STRIDE_MATCH",
                "Stride Speed (Zero Slide)",
                "Walk at natural stride speed so foot cycles match travel distance",
            ),
            (
                "FIT_RANGE",
                "Fit Full Curve to Frame Range",
                "Scale cycle cadence so start-to-end frames cover the entire curve",
            ),
        ],
        default="STRIDE_MATCH",
        update=_on_live_param_changed,
    )
    speed_scale: bpy.props.FloatProperty(
        name="Speed Scale",
        description="Multiplier on natural walk speed and cycle cadence",
        default=1.0,
        min=0.1,
        max=5.0,
        update=_on_live_param_changed,
    )
    start_offset: bpy.props.FloatProperty(
        name="Start Distance",
        description="Starting offset along the curve in meters",
        default=0.0,
        min=0.0,
        max=500.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    stop_at_end: bpy.props.BoolProperty(
        name="Stop at Path End",
        description="Stop and settle into a standing pose when reaching the end of an open curve",
        default=True,
        update=_on_live_param_changed,
    )
    settle_frames: bpy.props.IntProperty(
        name="Settle Frames",
        description="Frames to smoothly plant all feet upon reaching the end of the path",
        default=8,
        min=0,
        max=60,
        update=_on_live_param_changed,
    )

    # Anti-slide & turn quality
    foot_lock_strength: bpy.props.FloatProperty(
        name="Foot Lock",
        description="World-space foot pinning strength during stance (1.0 = zero foot sliding)",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    preserve_foot_roll: bpy.props.BoolProperty(
        name="Preserve Heel/Toe Roll",
        description="Keep local ankle pitch roll while locking planted world position and heading",
        default=True,
        update=_on_live_param_changed,
    )
    turn_smoothing: bpy.props.FloatProperty(
        name="Turn Lookahead",
        description="Smooth heading across wheelbase around sharp turns",
        default=0.85,
        min=0.0,
        max=3.0,
        update=_on_live_param_changed,
    )
    bank_into_turns: bpy.props.BoolProperty(
        name="Bank Into Turns",
        description="Subtly lean the body inward around tight turns",
        default=True,
        update=_on_live_param_changed,
    )
    bank_amount: bpy.props.FloatProperty(
        name="Bank Strength",
        default=0.14,
        min=0.0,
        max=1.0,
        update=_on_live_param_changed,
    )
    align_slope_pitch: bpy.props.BoolProperty(
        name="Align Slope Pitch",
        description="Tilt character slightly along uphill/downhill curve slopes",
        default=False,
        update=_on_live_param_changed,
    )
    slope_lean_amount: bpy.props.FloatProperty(
        name="Slope Lean Strength",
        description="Forward/back pitch intensity when walking up or down steep terrain slopes",
        default=0.35,
        min=-1.0,
        max=2.0,
        update=_on_live_param_changed,
    )
    adaptive_slope_speed: bpy.props.FloatProperty(
        name="Adaptive Slope Speed",
        description="Automatically modulate walk speed slower uphill and slightly brisker downhill",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    anti_overstretch: bpy.props.BoolProperty(
        name="Anti-Overstretch Drop",
        description="Lower root slightly on tight outer turns to avoid leg IK popping",
        default=True,
        update=_on_live_param_changed,
    )
    step_impact_weight: bpy.props.FloatProperty(
        name="Step Impact Cushion",
        description="Subtle pelvis weight absorption settle right after each foot contact",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    prevent_foot_collision: bpy.props.BoolProperty(
        name="Foot Collision Guard",
        description="Push swing feet apart laterally around tight turns so left/right feet never cross",
        default=True,
        update=_on_live_param_changed,
    )
    min_foot_separation: bpy.props.FloatProperty(
        name="Min Foot Separation",
        description="Minimum lateral clearance maintained between left and right feet",
        default=0.13,
        min=0.02,
        max=1.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    head_look_into_turns: bpy.props.BoolProperty(
        name="Head Look Into Turns",
        description="Subtly turn the head ahead toward upcoming corners",
        default=True,
        update=_on_live_param_changed,
    )

    ground_mode: bpy.props.EnumProperty(
        name="Ground Mode",
        items=[
            ("FLAT", "Flat Floor", "Keep steps level with Floor Height / path start Z"),
            ("CURVE_Z", "Follow Curve Z", "Follow 3D elevation of the path curve"),
            ("TERRAIN_MESH", "Snap to Ground Mesh", "Raycast planted feet onto Ground Mesh"),
        ],
        default="CURVE_Z",
        update=_on_live_param_changed,
    )
    ground_level: bpy.props.FloatProperty(
        name="Floor Height (Z)",
        description="World Z floor height used in Flat Floor mode and Snap Path to Ground",
        default=0.0,
        min=-1000.0,
        max=1000.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    terrain_foot_conform: bpy.props.FloatProperty(
        name="Terrain Foot Conform",
        description="Align planted foot sole orientation to terrain surface normal slopes",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )

    # --- Speed ramps, start/stop easing & path events -----------------------------
    start_delay_frames: bpy.props.IntProperty(
        name="Start Delay",
        description="Frames to stand still at the start before walking off",
        default=0,
        min=0,
        max=2000,
        update=_on_live_param_changed,
    )
    ease_in_frames: bpy.props.IntProperty(
        name="Ease-In Frames",
        description="Accelerate from a standing pose over this many frames (0 = start at full speed)",
        default=0,
        min=0,
        max=240,
        update=_on_live_param_changed,
    )
    brake_distance: bpy.props.FloatProperty(
        name="Brake Distance",
        description="Decelerate smoothly over this distance before pauses and the path end (0 = instant stop)",
        default=0.0,
        min=0.0,
        max=20.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    end_offset: bpy.props.FloatProperty(
        name="Stop Before End",
        description="Stop this distance before the end of the path (useful for crowds)",
        default=0.0,
        min=0.0,
        max=500.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    path_events: bpy.props.CollectionProperty(
        name="Path Events",
        type=FootWorkPathEvent,
    )
    active_event_index: bpy.props.IntProperty(name="Active Event", default=0, min=0)

    # --- Facing, backwards / strafe walking & turn-in-place -------------------------
    facing_mode: bpy.props.EnumProperty(
        name="Facing",
        description="Body facing relative to the travel direction",
        items=FACING_ITEMS,
        default="FORWARD",
        update=_on_live_param_changed,
    )
    facing_angle: bpy.props.FloatProperty(
        name="Facing Angle (°)",
        description="Custom body yaw offset in degrees (CCW from travel direction)",
        default=45.0,
        min=-360.0,
        max=360.0,
        update=_on_live_param_changed,
    )
    turn_in_place: bpy.props.BoolProperty(
        name="Turn In Place at Corners",
        description="Stop at sharp corners and pivot with small in-place steps before walking on",
        default=False,
        update=_on_live_param_changed,
    )
    turn_in_place_angle: bpy.props.FloatProperty(
        name="Corner Angle (°)",
        description="Minimum heading change (within ~0.5m of path) that triggers a turn-in-place",
        default=70.0,
        min=20.0,
        max=180.0,
        update=_on_live_param_changed,
    )
    turn_in_place_speed: bpy.props.FloatProperty(
        name="Pivot Speed (°/s)",
        description="Rotation speed while pivoting in place",
        default=120.0,
        min=10.0,
        max=720.0,
        update=_on_live_param_changed,
    )

    # --- Stairs & step-up detection ---------------------------------------------------
    stair_mode: bpy.props.BoolProperty(
        name="Stairs / Step-Up Detection",
        description=(
            "Snap whole foot (heel to toe) onto ledges, lift swing feet over step edges and "
            "smooth the body height across steps (works with Ground Mesh / Curve Z)"
        ),
        default=False,
        update=_on_live_param_changed,
    )
    step_clearance: bpy.props.FloatProperty(
        name="Edge Clearance",
        description="Extra toe clearance above step edges during swing",
        default=0.04,
        min=0.0,
        max=1.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    foot_length: bpy.props.FloatProperty(
        name="Foot Length",
        description="Heel-to-toe length used for footprint ground sampling (0 = auto)",
        default=0.0,
        min=0.0,
        max=3.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    body_height_smoothing: bpy.props.FloatProperty(
        name="Body Height Smoothing",
        description="Distance window used to smooth body height over stairs and bumps",
        default=0.6,
        min=0.0,
        max=5.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )

    # --- Look-at target ---------------------------------------------------------------
    look_at_target: bpy.props.PointerProperty(
        name="Look At",
        type=bpy.types.Object,
        description="Head, neck and chest track this object while walking",
        update=_on_live_param_changed,
    )
    look_at_influence: bpy.props.FloatProperty(
        name="Look Influence",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    look_at_max_angle: bpy.props.FloatProperty(
        name="Max Head Turn (°)",
        description="Maximum combined chest+neck+head yaw toward the target",
        default=80.0,
        min=10.0,
        max=150.0,
        update=_on_live_param_changed,
    )
    look_at_pitch: bpy.props.BoolProperty(
        name="Look Up / Down",
        description="Also pitch the head toward targets above or below eye level",
        default=True,
        update=_on_live_param_changed,
    )

    # --- Crowd lane & phase offsets ---------------------------------------------------
    lateral_offset: bpy.props.FloatProperty(
        name="Lane Offset",
        description="Walk parallel to the path at this sideways offset (+ = right)",
        default=0.0,
        min=-100.0,
        max=100.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    phase_offset: bpy.props.FloatProperty(
        name="Cycle Phase Offset",
        description="Start the walk cycle at this fraction of the cycle (de-syncs crowds)",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    crowd_group: bpy.props.StringProperty(
        name="Crowd Group",
        description="Name of the crowd this setup belongs to",
        default="",
    )
    sync_crowd_live: bpy.props.BoolProperty(
        name="Sync Crowd Live",
        description="Propagate live gait and path updates to crowd siblings in real time",
        default=True,
        update=_on_live_param_changed,
    )

    use_nla_layer: bpy.props.BoolProperty(
        name="Push to NLA Layer",
        description="Keep solved walk in an NLA FootWork_Base track so additive acting layers stack non-destructively",
        default=False,
        update=_on_live_param_changed,
    )
    acting_action: bpy.props.PointerProperty(
        name="Additive Acting Layer",
        type=bpy.types.Action,
        description="Optional additive animation clip layered on top of FootWork_Base NLA track",
        update=_on_live_param_changed,
    )

    live_update: bpy.props.BoolProperty(
        name="Live Path Update",
        description="Automatically re-solve walk whenever the path curve or sliders are edited",
        default=True,
        update=_on_live_toggle_changed,
    )
    realtime_preview_mode: bpy.props.EnumProperty(
        name="Real-Time Scope",
        description="Solve full timeline or a fast rolling window around playhead during live edits",
        items=[
            ("FULL", "Full Range", "Solve entire frame range on every update"),
            (
                "PLAYBACK_WINDOW",
                "Playhead Window (Fast Long Shots)",
                "Solve a rolling window around current frame during live drags for ultra-low latency",
            ),
        ],
        default="FULL",
        update=_on_live_param_changed,
    )
    preview_window_radius: bpy.props.IntProperty(
        name="Window Radius (Frames)",
        description="Frames before and after current playhead solved in Playhead Window mode",
        default=60,
        min=12,
        max=500,
        update=_on_live_param_changed,
    )
    show_footstep_overlay: bpy.props.BoolProperty(
        name="Show Footstep Overlay",
        description="Display solved footstep anchors in the 3D Viewport",
        default=True,
        update=_on_overlay_toggle_changed,
    )

    # --- v2.3.0 Secondary Overlap & Inertia (Spring Physics) ---
    enable_secondary_overlap: bpy.props.BoolProperty(
        name="Secondary Overlap & Inertia",
        description="Add live physically damped spring follow-through on spine, head, arms & prop",
        default=False,
        update=_on_live_param_changed,
    )
    overlap_strength: bpy.props.FloatProperty(
        name="Overlap Strength",
        description="Amplitude of acceleration, braking, turn inertia, and landing bounce",
        default=0.65,
        min=0.0,
        max=2.0,
        update=_on_live_param_changed,
    )
    overlap_damping: bpy.props.FloatProperty(
        name="Spring Damping",
        description="Higher values settle quickly; lower values add lively elastic bounce",
        default=0.45,
        min=0.1,
        max=1.0,
        update=_on_live_param_changed,
    )
    overlap_stiffness: bpy.props.FloatProperty(
        name="Spring Stiffness",
        description="Natural spring frequency (higher = snappier response)",
        default=2.2,
        min=0.5,
        max=6.0,
        update=_on_live_param_changed,
    )
    overlap_delay_frames: bpy.props.FloatProperty(
        name="Chain Delay (f)",
        description="Hierarchical follow-through frame lag from spine to head/arms/prop",
        default=2.0,
        min=0.0,
        max=8.0,
        update=_on_live_param_changed,
    )
    overlap_prop_bone: bpy.props.StringProperty(
        name="Tail / Cape / Prop Bone",
        description="Optional extra bone (tail, cape, ponytail, bag) receiving strong spring drag",
        default="",
        update=_on_live_param_changed,
    )

    # --- v2.3.0 Start / Stop / Pivot-Turn Transitions ---
    enable_smart_transitions: bpy.props.BoolProperty(
        name="Smart Start / Stop / Pivot",
        description="Add procedural anticipation launch, brake settle, corner lead-in, or custom transition clips",
        default=False,
        update=_on_live_param_changed,
    )
    transition_start_frames: bpy.props.IntProperty(
        name="Start Transition (f)",
        description="Frame duration for idle-to-walk anticipation launch",
        default=14,
        min=4,
        max=60,
        update=_on_live_param_changed,
    )
    transition_stop_frames: bpy.props.IntProperty(
        name="Stop Transition (f)",
        description="Frame duration for walk-to-idle brake settle",
        default=16,
        min=4,
        max=60,
        update=_on_live_param_changed,
    )
    pivot_turn_anticipation: bpy.props.FloatProperty(
        name="Pivot Lead-In",
        description="Head/chest anticipation lead-in and counter-hip twist around sharp corners",
        default=0.75,
        min=0.0,
        max=1.5,
        update=_on_live_param_changed,
    )
    start_transition_action: bpy.props.PointerProperty(
        name="Start Clip",
        type=bpy.types.Action,
        description="Optional custom Idle-to-Walk action blended during launch",
        update=_on_live_param_changed,
    )
    stop_transition_action: bpy.props.PointerProperty(
        name="Stop Clip",
        type=bpy.types.Action,
        description="Optional custom Walk-to-Idle action blended during stopping",
        update=_on_live_param_changed,
    )
    pivot_turn_action: bpy.props.PointerProperty(
        name="Pivot Turn Clip",
        type=bpy.types.Action,
        description="Optional custom 90°/180° Pivot Turn action blended around sharp corners",
        update=_on_live_param_changed,
    )

    # --- v2.3.0 Upper-Body Pose & Cycle Layering ---
    upper_body_overlay: bpy.props.EnumProperty(
        name="Upper-Body Overlay",
        description="Layer an upper-body pose or animated gesture over any walk without affecting feet",
        items=[
            ("NONE", "None (Base Walk)", "Use the base walk action's upper body"),
            ("CARRY_BOX", "Carry Box / Crate", "Both arms forward supporting a box with slight counter-lean"),
            ("CARRY_RIFLE", "Carry Tool / Rifle", "Two-handed asymmetric ready stance with stabilized head"),
            ("HOLD_PHONE", "Look at Phone", "Arm raised holding phone while gazing downward"),
            ("HANDS_POCKETS", "Hands in Pockets", "Elbows tucked, relaxed dropped shoulders, wrists at hips"),
            ("WAVE_GREET", "Wave / Greeting", "Right arm raised waving live while walking naturally"),
            ("FLASHLIGHT", "Hold Torch / Lantern", "Arm extended steady forward with gentle scanning sweep"),
            ("CUSTOM_UPPER", "Custom Upper Action", "Blend a custom Blender Action onto upper-body bones only"),
        ],
        default="NONE",
        update=_on_live_param_changed,
    )
    upper_body_overlay_blend: bpy.props.FloatProperty(
        name="Overlay Blend",
        description="Blend weight of the upper-body overlay over the base walk",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    upper_body_overlay_action: bpy.props.PointerProperty(
        name="Upper-Body Action",
        type=bpy.types.Action,
        description="Custom Action blended onto upper-body bones when mode is Custom Upper Action",
        update=_on_live_param_changed,
    )
    upper_body_wave_speed: bpy.props.FloatProperty(
        name="Gesture Cadence",
        description="Speed multiplier for animated upper-body overlays (Wave / Torch Scan)",
        default=1.0,
        min=0.2,
        max=3.0,
        update=_on_live_param_changed,
    )

    # --- v2.3.0 Viewport Interaction, Heatmaps & Live Foot-Arc Trajectories ---
    show_event_gizmos: bpy.props.BoolProperty(
        name="3D Event Gizmos",
        description="Show draggable 3D gizmos on the walk path curve for Pause/Speed/Gait/Facing/Jump events",
        default=True,
        update=_on_overlay_toggle_changed,
    )
    path_heatmap_mode: bpy.props.EnumProperty(
        name="Path Heatmap",
        description="Color-code the walk path in the 3D Viewport by speed, slope, or turn tightness",
        items=[
            ("OFF", "Off", "Disable path heatmap overlay"),
            ("SPEED", "Speed", "Blue (slow/pause) -> Green (walk) -> Orange/Red (fast/run)"),
            ("SLOPE", "Slope", "Green (flat) -> Yellow (grade) -> Red (steep incline/decline)"),
            ("CURVATURE", "Curvature", "Cyan (straight) -> Amber (bend) -> Magenta (sharp corner)"),
        ],
        default="OFF",
        update=_on_overlay_toggle_changed,
    )
    show_foot_trajectories: bpy.props.BoolProperty(
        name="Live Foot Arcs",
        description="Draw 3D foot motion-path arcs and keyframe handles live in the viewport",
        default=False,
        update=_on_trajectory_toggle_changed,
    )
    trajectory_show_keys: bpy.props.BoolProperty(
        name="Show Keyframe Dots",
        description="Display Bezier smooth keys and crisp Vector contact key markers along foot arcs",
        default=True,
        update=_on_overlay_toggle_changed,
    )
    trajectory_window_frames: bpy.props.IntProperty(
        name="Arc Window (0=All)",
        description="Limit foot trajectory arcs to +/- N frames around the current playhead (0 = entire path)",
        default=0,
        min=0,
        max=240,
        update=_on_overlay_toggle_changed,
    )

    # Read-only diagnostics
    last_path_length_m: bpy.props.FloatProperty(name="Path Length", default=0.0)
    last_step_count: bpy.props.IntProperty(name="Step Count", default=0)
    last_max_slide_mm: bpy.props.FloatProperty(name="Max Slide (mm)", default=0.0)
    last_solve_ms: bpy.props.FloatProperty(name="Solve Time (ms)", default=0.0)
    last_backend_used: bpy.props.StringProperty(name="Solver Backend", default="Rust Native")
    status_message: bpy.props.StringProperty(
        name="Status",
        default="Select feet + root in Pose Mode and click Create Walk Path",
    )


class FootWorkSceneState(bpy.types.PropertyGroup):
    """Scene-level container of all character FootWork setups."""

    setups: bpy.props.CollectionProperty(
        name="Walk Setups",
        type=FootWorkRigSetup,
    )
    active_setup_index: bpy.props.IntProperty(
        name="Active Setup",
        default=0,
        min=0,
    )


class FootWorkPreferences(bpy.types.AddonPreferences):
    """Addon preferences stored per Blender installation."""

    bl_idname = __package__

    default_samples_per_segment: bpy.props.IntProperty(
        name="Curve Samples / Segment",
        description="Resolution used for arc-length sampling",
        default=64,
        min=16,
        max=256,
    )
    overlay_left_color: bpy.props.FloatVectorProperty(
        name="Left Step Color",
        subtype="COLOR",
        size=4,
        default=(0.15, 0.85, 0.95, 0.85),
        min=0.0,
        max=1.0,
    )
    overlay_right_color: bpy.props.FloatVectorProperty(
        name="Right Step Color",
        subtype="COLOR",
        size=4,
        default=(1.0, 0.55, 0.15, 0.85),
        min=0.0,
        max=1.0,
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.prop(self, "default_samples_per_segment")
        row = layout.row(align=True)
        row.prop(self, "overlay_left_color")
        row.prop(self, "overlay_right_color")


def get_active_setup(scene: bpy.types.Scene) -> FootWorkRigSetup | None:
    state = getattr(scene, "footwork_state", None)
    if state is None or len(state.setups) == 0:
        return None
    idx = max(0, min(state.active_setup_index, len(state.setups) - 1))
    return state.setups[idx]


def find_or_create_setup(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
) -> FootWorkRigSetup:
    state = scene.footwork_state
    for i, s in enumerate(state.setups):
        if s.armature_object == arm_obj:
            state.active_setup_index = i
            return s

    setup = state.setups.add()
    setup.setup_label = arm_obj.name
    setup.armature_object = arm_obj
    state.active_setup_index = len(state.setups) - 1
    return setup


CLASSES = (
    FootWorkFootSlot,
    FootWorkPathEvent,
    FootWorkRigSetup,
    FootWorkSceneState,
    FootWorkPreferences,
)
