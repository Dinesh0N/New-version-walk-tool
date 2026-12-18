# FootWork Walk Path — Blender 5.0–5.3 Extension (`v2.3.0`)

A complete Blender 5.0–5.3 Extension (`footwork_walk`) for making **Rigify Human rigs, Linked / Library Override rigs, bipeds, quadrupeds (horses), and multi-legged creatures** walk along editable 3D paths with **zero foot sliding** on curves, slopes, stairs, and terrain meshes — accelerated by a **native Rust backend (`libfootwork_core`, ABI 200)**.

## What's New in `v2.3.0`

- **Motion Realism & Overlays (Real-Time, 0.0 mm Planted-Foot Slide)**:
  - **Jump / Gap / Drop Path Events (`JUMP`)**: Place jumps along any walk curve with live ballistic arc height, horizontal span, takeoff anticipation crouch (feet planted, 0.0 mm slide), mid-air leg/foot tuck, landing compression & damped recovery (feet planted, 0.0 mm slide), plus airborne torso pitch & arm lift.
  - **Secondary Overlap & Inertia (Spring/Drag Physics)**: Sub-stepped damped second-order spring ODE reacting live to forward acceleration/braking, corner turning yaw velocity, and vertical jump impulses with hierarchical phase lag across **Spine → Neck → Head → Arms → Optional Tail/Cape/Prop Bone**.
  - **Dedicated Start / Stop / Pivot-Turn Transitions**: Procedural anticipation launch, braking settle, and sharp-corner head/chest lead-in — plus optional custom Blender Action clips (`Start Clip`, `Stop Clip`, `Pivot Clip`) blended over smooth transition envelopes without affecting locked feet.
  - **Upper-Body Pose & Cycle Layering**: Non-destructive live upper-body presets (**Carry Box**, **Carry Rifle / Two-Handed**, **Hold / Check Phone**, **Hands in Pockets**, **Wave / Greet**, **Hold Flashlight / Scan**, plus **Custom Upper-Body Action** clip) with real-time blend & wave/scan speed sliders.
- **Viewport Interaction & Curve Controls (Vulkan-Safe Cached GPU)**:
  - **Interactive 3D Path Event Gizmos**: Drag Pause, Speed, Gait, Facing, and Jump markers directly along the 3D path curve in the Viewport (`FOOTWORK_GGT_path_events`) with instant live re-solving, plus **Click to Place Event on Path (3D)** (`footwork.place_event_on_path`) using 3D ray-to-curve projection.
  - **Speed, Slope & Curvature Heatmap Overlay**: Switch instantaneously between **Off**, **Travel Speed**, **Path Slope**, and **Turn Curvature** color-coded heatmaps (`SMOOTH_COLOR` cached `GPUBatch`) with zero re-solve cost.
  - **Live Foot-Arc Trajectories & Keyframe Dots**: Visualize cached 3D foot swing arcs per foot around the playhead with live keyframe dots highlighting smooth Bezier swing keys vs. crisp `VECTOR` planted contact keys.

## Core Capabilities (`v2.1.0`–`v2.3.0`)

- **25 Animation Presets & 16 Live Rig Bone Sliders**: Covers Rigify Human, generic bipeds, and quadrupeds with auto-detected spine/neck/head/shoulder/arm/pole controls, real-time bone offsets, treadmill preview, and JSON preset import/export.
- **Clean Keyframes & Bezier Handle Types**: Live Dense, Dense Bezier, Clean Reduced, and Stepped Key Poses modes with `AUTO_CLAMPED` / `AUTO` / `VECTOR` / `ALIGNED` / `FREE` handles, **Smart Contact Handles**, L/R mirroring, upper-body smoothing, and clean Take snapshots.
- **Real-Time Performance**: Native Rust backend (`ABI 200`), 0 ms playback scrubbing via ID-gated depsgraph updates, cached `GPUBatch` viewport overlays, fast NumPy cycle synthesis, zero-`frame_set` look-at sampling, and Playhead Window Preview mode.
- **Full Linked Rig & Library Override Support**: Works directly from Linked Collection Instances, Linked Armatures, System Overrides, or Armature-deformed Character Meshes with automatic custom-property unlocking, `Unlock / Resync Override`, `Make Source Action Local`, and safe crowd duplication.

## Installation (Blender 5.0–5.3)

1. Open **Blender 5.3**.
2. Go to **Edit → Preferences → Get Extensions** (or **Add-ons**).
3. Click the top-right dropdown (`⌄`) → **Install from Disk...**.
4. Select `footwork_walk-2.3.0.zip`.
5. Ensure **FootWork Walk Path** is enabled.

Alternatively, via CLI:
```bash
blender --command extension install-file -r user_default --enable footwork_walk-2.3.0.zip
```

## Quick Start (Local, Linked & Rigify Human Workflow)

1. Open the **3D Viewport Sidebar (`N`) → `FootWork`** tab.
2. Select a **Rigify Human Rig / Meta-Rig**, **Linked Collection Instance**, **Linked Rig / Override**, **Rigged Character Mesh**, or any **Custom IK Armature**.
3. Click **Create Walk Path**, **Make Override & Walk Path**, **Draw Walk Path**, or any **Path Shape Preset** (`S-Curve`, `Circle`, `Fig-8`, `Ramp`).
4. Tune **Walk Cycle & Rigify Gait**, **Real-Time Walk Adjustments**, **Motion Realism & Overlays** (jumps, spring overlap, transitions, upper-body poses), **Viewport Gizmos, Heatmap & Arcs**, and **Clean Keyframes & Handle Types** live in real time.

> Want to test right away? Click **Spawn Rigify Human**, **Demo Biped**, or **Demo Horse** in the `FootWork` panel.

## Building & Testing the Native Rust Core

Linux `x86_64` binary (`footwork_walk/bin/libfootwork_core.so`, ABI `200`) is pre-bundled. To rebuild or run Rust unit tests locally:
```bash
cd rust/footwork_core
cargo test --release
cargo build --release
cp target/release/libfootwork_core.so ../../footwork_walk/bin/libfootwork_core.so
```
Windows (`.dll`) and macOS (`.dylib`) builds are also automated via `.github/workflows/build-rust.yml`.

## Verification

Run the offline Python / AST / ABI-200 `ctypes` test suite (no Blender required):
```bash
python3 tests/test_unit_offline.py
```

Run the full headless Blender 5.3 verification suite (**Lifecycle + Tests A–Y**):
```bash
blender -b --factory-startup --python-exit-code 1 -P tests/test_footwork_53.py
```
