import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GAIT_PRESETS,
  GAIT_PRESET_MAP,
  createDefaultParamsForPreset,
  evalFootCycleOffset,
  evaluateGaitFrame,
  exportBlenderPresetJson,
  parseBlenderPresetJson,
} from './gaitEngine';

test('exposes all 14 FootWork v2.1.0 gait presets across biped, quadruped, and multi-leg', () => {
  assert.equal(GAIT_PRESETS.length, 14);
  assert.equal(GAIT_PRESET_MAP.BIPED_LIMP.phases[1], 0.38);
  assert.deepEqual(GAIT_PRESET_MAP.QUAD_CANTER.phases, [0.28, 0.62, 0.0, 0.28]);
  assert.deepEqual(GAIT_PRESET_MAP.QUAD_GALLOP.phases, [0.48, 0.68, 0.0, 0.18]);
  assert.equal(GAIT_PRESET_MAP.MULTI_ALT.footCount, 6);
});

test('stance phase guarantees zero foot lift and monotonic backward progression', () => {
  const s0 = evalFootCycleOffset(0.05, 0.60, 1.0, 0.16, 0.14);
  const s1 = evalFootCycleOffset(0.50, 0.60, 1.0, 0.16, 0.14);
  assert.equal(s0.inStance, true);
  assert.equal(s1.inStance, true);
  assert.equal(s0.liftZ, 0.0);
  assert.equal(s1.liftZ, 0.0);
  assert.ok(s0.forwardX > s1.forwardX, 'Foot must sweep backward during stance to prevent ground slide');
});

test('swing phase lifts foot cleanly off the ground', () => {
  const swingMid = evalFootCycleOffset(0.80, 0.60, 1.0, 0.20, 0.14);
  assert.equal(swingMid.inStance, false);
  assert.ok(swingMid.liftZ > 0.15, `Expected positive swing lift, got ${swingMid.liftZ}`);
});

test('live adjustments modulate stride, step height, treadmill lock, and foot Z offset', () => {
  const base = createDefaultParamsForPreset('BIPED_WALK');
  const mod = {
    ...base,
    stride_scale_live: 1.5,
    step_height_scale_live: 1.4,
    foot_z_offset: 0.05,
    treadmill_preview: true,
  };
  const fBase = evaluateGaitFrame(base, 1.2);
  const fMod = evaluateGaitFrame(mod, 1.2);

  assert.ok(fBase.travelDistance > 1.0);
  assert.equal(fMod.travelDistance, 0);
  assert.ok(Math.abs(fMod.effectiveStride - fBase.effectiveStride * 1.5) < 1e-6);
  assert.ok(Math.abs(fMod.effectiveStepHeight - fBase.effectiveStepHeight * 1.4) < 1e-6);
  for (const foot of fMod.feet) {
    assert.ok(foot.heightZ >= 0.05 - 1e-6);
  }
});

test('Blender footwork_preset_v2 JSON export/import round-trips and rejects invalid payloads', () => {
  const params = {
    ...createDefaultParamsForPreset('QUAD_CANTER'),
    stride_scale_live: 1.25,
    gait_asymmetry: -0.2,
    treadmill_preview: true,
  };
  const json = exportBlenderPresetJson(params);
  const parsed = parseBlenderPresetJson(json, createDefaultParamsForPreset('BIPED_WALK'));
  assert.equal(parsed.ok, true);
  if (parsed.ok) {
    assert.equal(parsed.params.gait_preset, 'QUAD_CANTER');
    assert.equal(parsed.params.stride_scale_live, 1.25);
    assert.equal(parsed.params.gait_asymmetry, -0.2);
    assert.equal(parsed.params.treadmill_preview, true);
  }

  const badFormat = parseBlenderPresetJson('{"format":"unknown_v1","params":{}}', params);
  assert.equal(badFormat.ok, false);

  const badJson = parseBlenderPresetJson('{not json', params);
  assert.equal(badJson.ok, false);
});
