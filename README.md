# FootWork Walk Path — Blender 5.0–5.3 Extension (`v2.1.0`)

A complete Blender 5.0–5.3 Extension (`footwork_walk`) for making **Rigify Human rigs, Linked / Library Override rigs, bipeds, quadrupeds (horses), and multi-legged creatures** walk along editable 3D paths with **zero foot sliding** on curves, slopes, stairs, and terrain meshes — accelerated by a **native Rust backend (`libfootwork_core`, ABI 200)**.

## What's New in `v2.1.0`

- **All Core Bugs Fixed**:
  - Fixed `live_handlers.unregister()` global scope & cleanup bug (resets `_SUPPRESS_DEPTH`, `_IS_SOLVING`, timers, and GPU caches cleanly on reload).
  - Fixed `ground_level` missing property on `FootWorkRigSetup`, linked `solved_action` overwrite guard in Python fallback, and `scene.objects` selection crashes on excluded/hidden collections (`compat.safe_select_objects`).
  - Fixed `hip_bob` / `hip_sway` minimum-floor clamping and non-walk `torso_lean_deg` responsiveness across all Rigify Human presets.
  - Added full Python-fallback solver parity (`adaptive_slope_speed`, `slope_lean_amount`, `terrain_foot_conform`, `step_impact_weight`, `prevent_foot_collision` + `min_foot_separation`).
- **Real-Time Performance Upgrades**:
  - **0 ms Playback Scrubbing**: `on_depsgraph_update_post` gates strictly on `depsgraph.updates` IDs touching tracked paths/grounds/targets.
  - **GPU Overlay `GPUBatch` Caching**: Footsteps and path markers compile into cached `GPUBatch` geometry keyed by solver revision, eliminating per-frame viewport redraw overhead.
  - **Fast Non-Rigify Live Sliders**: Generic biped/quadruped/creature procedural cycles now use zero-depsgraph NumPy/Rust batch synthesis and pre-primed cycle caches.
  - **Zero-`frame_set` Look-At Sampling**: Directly evaluates keyframed `look_at_target` F-curves without stepping the timeline.
  - **Playhead Window Preview Mode** (`realtime_preview_mode = PLAYBACK_WINDOW`) & staggered interactive crowd sync for ultra-smooth live editing on long shots and large crowds.
  - **Faster Exact Depsgraph Bake**: Resets unselected pose bones once instead of every frame (major speedup on 700-bone Rigify rigs).
- **Full Linked Rig & Library Override Support**:
  - Select **Linked Collection Instances**, **Linked Armatures**, **System Overrides**, or even an **Armature-deformed Character Mesh** — works with **Create Walk Path**, **Make Override & Walk Path**, and **Draw Walk Path**.
  - Dynamic custom-property & `animation_data` override unlocking across all pose bones + 1-click **Unlock / Resync Override** (`footwork.unlock_override_rig`).
  - **Make Source Action Local** (`footwork.localize_linked_action`) for linked read-only actions + read-only library NLA track protection in `sync_nla_walk_strip`.
  - Safe Library Override crowd duplication (prevents shared local `solved_action` mutation).
- **Real-Time Walk Animation Generation & Live Adjustments**:
  - **7 New Gait Presets**: `Casual Stroll`, `March`, `Limp / Injured`, `Tired / Heavy`, `Sprint`, `Quadruped Canter (3-Beat)`, and `Quadruped Gallop (4-Beat)` (14 presets total).
  - **Real-Time Walk Adjustments Panel** (works live on procedural, custom imported, AND linked walk actions with 0.000 mm foot slide):
    - `Treadmill Preview` (walk in place in real time)
    - `Live Stride Scale`, `Live Step Lift`, `Foot Height Offset` (boot/sole thickness), `Hip Height Offset` (crouch/rise while keeping planted feet locked), `Gait Asymmetry` (live limp slider), and seeded `Organic Motion` noise.
  - **Expanded Rigify Biomechanics**: `Hip Twist`, `Chest Counter-Twist`, and `Elbow Bend`.
  - **New Path & Workflow Tools**: `Toggle Path Loop`, `Resample Path`, `Flatten Path Z`, `Align Path to Rig`, `Copy Setup to Selected Rigs`, and portable **JSON Preset Export / Import**.

## Installation (Blender 5.0–5.3)

1. Open **Blender 5.3**.
2. Go to **Edit → Preferences → Get Extensions** (or **Add-ons**).
3. Click the top-right dropdown (`⌄`) → **Install from Disk...**.
4. Select `footwork_walk-2.1.0.zip`.
5. Ensure **FootWork Walk Path** is enabled.

Alternatively, via CLI:
```bash
blender --command extension install-file -r user_default --enable footwork_walk-2.1.0.zip
```

## Quick Start (Local, Linked & Rigify Human Workflow)

1. Open the **3D Viewport Sidebar (`N`) → `FootWork`** tab.
2. Select a **Rigify Human Rig / Meta-Rig**, **Linked Collection Instance**, **Linked Rig / Override**, **Rigged Character Mesh**, or any **Custom IK Armature**.
3. Click **Create Walk Path**, **Make Override & Walk Path**, or **Draw Walk Path** (sketch freehand in the viewport; meet the start point to auto-close a loop).
4. Adjust any **Walk Cycle & Rigify Gait**, **Real-Time Walk Adjustments**, **Path / Terrain / Stairs**, **Speed & Gait Events**, **Facing / Look-At**, or **Crowd** slider — everything updates live in real time.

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

Run the full headless Blender 5.3 verification suite (**Lifecycle + Tests A–U**):
```bash
blender -b --factory-startup --python-exit-code 1 -P tests/test_footwork_53.py
```
