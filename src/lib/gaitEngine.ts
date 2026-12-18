export type GaitCategory = 'biped' | 'quadruped' | 'multi';

export type GaitPresetId =
  | 'BIPED_WALK'
  | 'BIPED_STROLL'
  | 'HUMAN_STRUT'
  | 'BIPED_MARCH'
  | 'BIPED_LIMP'
  | 'BIPED_TIRED'
  | 'BIPED_RUN'
  | 'BIPED_SPRINT'
  | 'BIPED_SNEAK'
  | 'QUAD_WALK'
  | 'QUAD_TROT'
  | 'QUAD_CANTER'
  | 'QUAD_GALLOP'
  | 'MULTI_ALT';

export interface GaitPresetMeta {
  id: GaitPresetId;
  label: string;
  category: GaitCategory;
  description: string;
  duty: number;
  pitchAmp: number;
  strideMul: number;
  liftMul: number;
  defaultSpeedMps: number;
  footCount: 2 | 4 | 6;
  phases: number[];
  footLabels: string[];
  /** Default posture overrides */
  hipBob: number;
  hipSway: number;
  torsoLeanDeg: number;
  armSwingAmount: number;
  hipTwistAmount: number;
  chestTwistAmount: number;
  elbowBendDeg: number;
}

export interface GaitSetupParams {
  gait_preset: GaitPresetId;
  walk_speed_mps: number;
  stride_scale: number;
  step_height: number;
  hip_bob: number;
  hip_sway: number;
  torso_lean_deg: number;
  arm_swing_amount: number;
  hip_twist_amount: number;
  chest_twist_amount: number;
  elbow_bend_deg: number;
  ground_level: number;
  /* Live v2.1 Adjustments */
  foot_z_offset: number;
  hip_height_offset: number;
  stride_scale_live: number;
  step_height_scale_live: number;
  gait_asymmetry: number;
  organic_noise: number;
  organic_seed: number;
  treadmill_preview: boolean;
  realtime_preview_mode: 'FULL_RANGE' | 'PLAYBACK_WINDOW';
  preview_window_radius: number;
}

export interface FootKinematicState {
  index: number;
  label: string;
  side: 'L' | 'R';
  row: number; // 0 = front/only, 1 = mid, 2 = rear
  phase: number;
  inStance: boolean;
  /** Forward displacement along travel axis in meters */
  forwardX: number;
  /** Vertical height above ground in meters */
  heightZ: number;
  /** Foot pitch in radians (positive = heel strike, negative = toe-off) */
  pitchRad: number;
  /** World X position for zero-slide footprint placement */
  worldX: number;
}

export interface EvaluatedGaitFrame {
  cyclePhase: number;
  travelDistance: number;
  effectiveStride: number;
  effectiveStepHeight: number;
  effectiveDuty: number;
  pelvisX: number;
  pelvisZ: number;
  pelvisSwayY: number;
  torsoPitchRad: number;
  hipTwistRad: number;
  chestTwistRad: number;
  leftArmSwingRad: number;
  rightArmSwingRad: number;
  elbowBendRad: number;
  feet: FootKinematicState[];
}

/** Exact mirror of footwork_walk/procedural_gait.py + rigify_human.py v2.1.0 presets */
export const GAIT_PRESETS: readonly GaitPresetMeta[] = [
  {
    id: 'BIPED_WALK',
    label: 'Biped Walk',
    category: 'biped',
    description: 'Natural balanced bipedal walk with double-support stance phase.',
    duty: 0.60,
    pitchAmp: 0.14,
    strideMul: 1.00,
    liftMul: 1.00,
    defaultSpeedMps: 1.35,
    footCount: 2,
    phases: [0.0, 0.5],
    footLabels: ['Foot.L', 'Foot.R'],
    hipBob: 0.045,
    hipSway: 0.032,
    torsoLeanDeg: 3.0,
    armSwingAmount: 1.0,
    hipTwistAmount: 1.0,
    chestTwistAmount: 1.0,
    elbowBendDeg: 18.0,
  },
  {
    id: 'BIPED_STROLL',
    label: 'Biped Stroll',
    category: 'biped',
    description: 'Relaxed low-effort casual walk with gentle lift and soft heel roll.',
    duty: 0.65,
    pitchAmp: 0.10,
    strideMul: 0.84,
    liftMul: 0.72,
    defaultSpeedMps: 1.0,
    footCount: 2,
    phases: [0.0, 0.5],
    footLabels: ['Foot.L', 'Foot.R'],
    hipBob: 0.030,
    hipSway: 0.028,
    torsoLeanDeg: 1.0,
    armSwingAmount: 0.65,
    hipTwistAmount: 0.75,
    chestTwistAmount: 0.75,
    elbowBendDeg: 12.0,
  },
  {
    id: 'HUMAN_STRUT',
    label: 'Human Strut',
    category: 'biped',
    description: 'Confident runway cadence with accented hip sway and counter-twist.',
    duty: 0.58,
    pitchAmp: 0.16,
    strideMul: 1.08,
    liftMul: 1.05,
    defaultSpeedMps: 1.5,
    footCount: 2,
    phases: [0.0, 0.5],
    footLabels: ['Foot.L', 'Foot.R'],
    hipBob: 0.052,
    hipSway: 0.055,
    torsoLeanDeg: -2.0,
    armSwingAmount: 1.2,
    hipTwistAmount: 1.45,
    chestTwistAmount: 1.35,
    elbowBendDeg: 14.0,
  },
  {
    id: 'BIPED_MARCH',
    label: 'Biped March',
    category: 'biped',
    description: 'Crisp high-knee march with upright spine and brisk arm drive.',
    duty: 0.56,
    pitchAmp: 0.18,
    strideMul: 1.05,
    liftMul: 1.45,
    defaultSpeedMps: 1.55,
    footCount: 2,
    phases: [0.0, 0.5],
    footLabels: ['Foot.L', 'Foot.R'],
    hipBob: 0.040,
    hipSway: 0.018,
    torsoLeanDeg: 0.0,
    armSwingAmount: 1.45,
    hipTwistAmount: 0.85,
    chestTwistAmount: 1.1,
    elbowBendDeg: 28.0,
  },
  {
    id: 'BIPED_LIMP',
    label: 'Biped Limp',
    category: 'biped',
    description: 'Asymmetrical favoring gait (0.0 / 0.38 phase offset) with dipped pelvis.',
    duty: 0.68,
    pitchAmp: 0.10,
    strideMul: 0.78,
    liftMul: 0.75,
    defaultSpeedMps: 0.85,
    footCount: 2,
    phases: [0.0, 0.38],
    footLabels: ['Foot.L', 'Foot.R'],
    hipBob: 0.062,
    hipSway: 0.058,
    torsoLeanDeg: 6.0,
    armSwingAmount: 0.55,
    hipTwistAmount: 0.7,
    chestTwistAmount: 0.8,
    elbowBendDeg: 22.0,
  },
  {
    id: 'BIPED_TIRED',
    label: 'Biped Tired',
    category: 'biped',
    description: 'Heavy low-clearance shuffle with slumped forward torso and slow duty.',
    duty: 0.70,
    pitchAmp: 0.06,
    strideMul: 0.74,
    liftMul: 0.55,
    defaultSpeedMps: 0.78,
    footCount: 2,
    phases: [0.0, 0.5],
    footLabels: ['Foot.L', 'Foot.R'],
    hipBob: 0.028,
    hipSway: 0.036,
    torsoLeanDeg: 9.5,
    armSwingAmount: 0.35,
    hipTwistAmount: 0.45,
    chestTwistAmount: 0.45,
    elbowBendDeg: 10.0,
  },
  {
    id: 'BIPED_RUN',
    label: 'Biped Run',
    category: 'biped',
    description: 'Flight-phase jogging/running cycle with 0.36 duty and forward drive.',
    duty: 0.36,
    pitchAmp: 0.22,
    strideMul: 1.38,
    liftMul: 1.55,
    defaultSpeedMps: 3.1,
    footCount: 2,
    phases: [0.0, 0.5],
    footLabels: ['Foot.L', 'Foot.R'],
    hipBob: 0.085,
    hipSway: 0.025,
    torsoLeanDeg: 12.0,
    armSwingAmount: 1.65,
    hipTwistAmount: 1.25,
    chestTwistAmount: 1.35,
    elbowBendDeg: 78.0,
  },
  {
    id: 'BIPED_SPRINT',
    label: 'Biped Sprint',
    category: 'biped',
    description: 'All-out 0.28 duty sprint with aggressive lean and bent pumping arms.',
    duty: 0.28,
    pitchAmp: 0.26,
    strideMul: 1.58,
    liftMul: 1.80,
    defaultSpeedMps: 4.8,
    footCount: 2,
    phases: [0.0, 0.5],
    footLabels: ['Foot.L', 'Foot.R'],
    hipBob: 0.095,
    hipSway: 0.020,
    torsoLeanDeg: 19.0,
    armSwingAmount: 1.95,
    hipTwistAmount: 1.4,
    chestTwistAmount: 1.5,
    elbowBendDeg: 94.0,
  },
  {
    id: 'BIPED_SNEAK',
    label: 'Biped Sneak',
    category: 'biped',
    description: 'Crouched high-duty (0.72) creeping walk with careful soft footfalls.',
    duty: 0.72,
    pitchAmp: 0.08,
    strideMul: 0.80,
    liftMul: 0.75,
    defaultSpeedMps: 0.75,
    footCount: 2,
    phases: [0.0, 0.5],
    footLabels: ['Foot.L', 'Foot.R'],
    hipBob: 0.018,
    hipSway: 0.030,
    torsoLeanDeg: 14.0,
    armSwingAmount: 0.40,
    hipTwistAmount: 0.65,
    chestTwistAmount: 0.65,
    elbowBendDeg: 45.0,
  },
  {
    id: 'QUAD_WALK',
    label: 'Quadruped Walk',
    category: 'quadruped',
    description: '4-beat lateral sequence horse/dog walk (RL -> FL -> RR -> FR).',
    duty: 0.72,
    pitchAmp: 0.12,
    strideMul: 1.00,
    liftMul: 1.00,
    defaultSpeedMps: 1.45,
    footCount: 4,
    phases: [0.25, 0.75, 0.0, 0.5],
    footLabels: ['Front.L', 'Front.R', 'Rear.L', 'Rear.R'],
    hipBob: 0.032,
    hipSway: 0.022,
    torsoLeanDeg: 0.0,
    armSwingAmount: 1.0,
    hipTwistAmount: 0.8,
    chestTwistAmount: 0.8,
    elbowBendDeg: 18.0,
  },
  {
    id: 'QUAD_TROT',
    label: 'Quadruped Trot',
    category: 'quadruped',
    description: '2-beat symmetrical diagonal trot: (FL + RR) paired against (FR + RL).',
    duty: 0.46,
    pitchAmp: 0.18,
    strideMul: 1.20,
    liftMul: 1.30,
    defaultSpeedMps: 2.6,
    footCount: 4,
    phases: [0.0, 0.5, 0.5, 0.0],
    footLabels: ['Front.L', 'Front.R', 'Rear.L', 'Rear.R'],
    hipBob: 0.055,
    hipSway: 0.018,
    torsoLeanDeg: 2.0,
    armSwingAmount: 1.0,
    hipTwistAmount: 0.9,
    chestTwistAmount: 0.9,
    elbowBendDeg: 18.0,
  },
  {
    id: 'QUAD_CANTER',
    label: 'Quadruped Canter',
    category: 'quadruped',
    description: '3-beat asymmetrical lope: RL (0.00) -> RR + FL (0.28) -> FR (0.62).',
    duty: 0.44,
    pitchAmp: 0.20,
    strideMul: 1.32,
    liftMul: 1.45,
    defaultSpeedMps: 3.8,
    footCount: 4,
    phases: [0.28, 0.62, 0.0, 0.28],
    footLabels: ['Front.L', 'Front.R', 'Rear.L', 'Rear.R'],
    hipBob: 0.072,
    hipSway: 0.016,
    torsoLeanDeg: 4.5,
    armSwingAmount: 1.0,
    hipTwistAmount: 1.0,
    chestTwistAmount: 1.0,
    elbowBendDeg: 18.0,
  },
  {
    id: 'QUAD_GALLOP',
    label: 'Quadruped Gallop',
    category: 'quadruped',
    description: '4-beat high-speed suspension gallop (0.00 -> 0.18 -> 0.48 -> 0.68).',
    duty: 0.34,
    pitchAmp: 0.24,
    strideMul: 1.58,
    liftMul: 1.70,
    defaultSpeedMps: 5.5,
    footCount: 4,
    phases: [0.48, 0.68, 0.0, 0.18],
    footLabels: ['Front.L', 'Front.R', 'Rear.L', 'Rear.R'],
    hipBob: 0.095,
    hipSway: 0.014,
    torsoLeanDeg: 7.0,
    armSwingAmount: 1.0,
    hipTwistAmount: 1.1,
    chestTwistAmount: 1.1,
    elbowBendDeg: 18.0,
  },
  {
    id: 'MULTI_ALT',
    label: 'Multi-Leg Tripod',
    category: 'multi',
    description: 'Alternating wave/tripod creature gait for 6+ legged rigs.',
    duty: 0.58,
    pitchAmp: 0.10,
    strideMul: 1.00,
    liftMul: 1.00,
    defaultSpeedMps: 1.3,
    footCount: 6,
    phases: [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],
    footLabels: ['Front.L', 'Front.R', 'Mid.L', 'Mid.R', 'Rear.L', 'Rear.R'],
    hipBob: 0.022,
    hipSway: 0.016,
    torsoLeanDeg: 0.0,
    armSwingAmount: 1.0,
    hipTwistAmount: 0.6,
    chestTwistAmount: 0.6,
    elbowBendDeg: 18.0,
  },
];

export const GAIT_PRESET_MAP: Record<GaitPresetId, GaitPresetMeta> = GAIT_PRESETS.reduce(
  (acc, item) => {
    acc[item.id] = item;
    return acc;
  },
  {} as Record<GaitPresetId, GaitPresetMeta>
);

export function createDefaultParamsForPreset(presetId: GaitPresetId): GaitSetupParams {
  const meta = GAIT_PRESET_MAP[presetId] ?? GAIT_PRESET_MAP.BIPED_WALK;
  return {
    gait_preset: meta.id,
    walk_speed_mps: meta.defaultSpeedMps,
    stride_scale: 1.0,
    step_height: 0.14,
    hip_bob: meta.hipBob,
    hip_sway: meta.hipSway,
    torso_lean_deg: meta.torsoLeanDeg,
    arm_swing_amount: meta.armSwingAmount,
    hip_twist_amount: meta.hipTwistAmount,
    chest_twist_amount: meta.chestTwistAmount,
    elbow_bend_deg: meta.elbowBendDeg,
    ground_level: 0.0,
    foot_z_offset: 0.0,
    hip_height_offset: 0.0,
    stride_scale_live: 1.0,
    step_height_scale_live: 1.0,
    gait_asymmetry: 0.0,
    organic_noise: 0.0,
    organic_seed: 1,
    treadmill_preview: false,
    realtime_preview_mode: 'FULL_RANGE',
    preview_window_radius: 48,
  };
}

/** Deterministic trigonometric hash matching footwork_solver.py organic noise pass */
export function deterministicOrganicNoise(t: number, seed: number, channel: number): number {
  const s = seed * 1.6180339 + channel * 2.7182818;
  return (
    0.55 * Math.sin(t * 2.13 + s) +
    0.30 * Math.sin(t * 4.71 + s * 1.9) +
    0.15 * Math.cos(t * 7.89 + s * 0.7)
  );
}

/** Exact port of _eval_foot_cycle_offset in footwork_walk/procedural_gait.py */
export function evalFootCycleOffset(
  uRaw: number,
  duty: number,
  stride: number,
  stepHeight: number,
  pitchAmp: number
): { forwardOff: number; liftZ: number; pitchRad: number; inStance: boolean } {
  const u = ((uRaw % 1) + 1) % 1;
  const clampedDuty = Math.min(0.92, Math.max(0.12, duty));

  if (u < clampedDuty) {
    const s = u / clampedDuty;
    const forwardOff = (0.5 - s) * stride;
    let pitchRad = 0;
    if (s < 0.16) {
      pitchRad = pitchAmp * (1.0 - s / 0.16);
    } else if (s > 0.80) {
      pitchRad = -pitchAmp * ((s - 0.80) / 0.20);
    }
    return { forwardOff, liftZ: 0.0, pitchRad, inStance: true };
  }

  const w = (u - clampedDuty) / Math.max(1.0 - clampedDuty, 1e-5);
  const slopeRatio = Math.min(0.6, (1.0 - clampedDuty) / Math.max(clampedDuty, 0.2));
  const m = -slopeRatio * stride;
  const w2 = w * w;
  const w3 = w2 * w;
  const h00 = 2.0 * w3 - 3.0 * w2 + 1.0;
  const h10 = w3 - 2.0 * w2 + w;
  const h01 = -2.0 * w3 + 3.0 * w2;
  const h11 = w3 - w2;
  const forwardOff = h00 * (-0.5 * stride) + h10 * m + h01 * (0.5 * stride) + h11 * m;
  const liftZ = stepHeight * Math.pow(Math.max(0, Math.sin(Math.PI * w)), 1.25);
  const pitchRad = pitchAmp * -Math.cos(Math.PI * w);
  return { forwardOff, liftZ, pitchRad, inStance: false };
}

/** Evaluate full rig kinematics at a given continuous time (seconds). */
export function evaluateGaitFrame(params: GaitSetupParams, timeSec: number): EvaluatedGaitFrame {
  const meta = GAIT_PRESET_MAP[params.gait_preset] ?? GAIT_PRESET_MAP.BIPED_WALK;
  const baseStride = meta.category === 'multi' ? 0.56 : 0.92;
  const effectiveStride = Math.max(
    0.15,
    baseStride * meta.strideMul * params.stride_scale * params.stride_scale_live
  );
  const effectiveStepHeight = Math.max(
    0.01,
    params.step_height * meta.liftMul * params.step_height_scale_live
  );

  // Cycle frequency = speed / stride (cycles per second)
  const speed = Math.max(0.05, params.walk_speed_mps);
  const cyclesPerSec = speed / effectiveStride;
  const totalCycles = timeSec * cyclesPerSec;
  const cyclePhase = ((totalCycles % 1) + 1) % 1;
  const travelDistance = params.treadmill_preview ? 0 : timeSec * speed;

  const noiseAmp = Math.max(0, params.organic_noise);
  const hipNoiseZ = noiseAmp * 0.025 * deterministicOrganicNoise(timeSec, params.organic_seed, 1);
  const hipNoisePitch = noiseAmp * 0.04 * deterministicOrganicNoise(timeSec, params.organic_seed, 2);

  // Double-frequency vertical hip bob peaking at mid-stance
  const bobWave = -Math.cos(cyclePhase * Math.PI * 4);
  const swayWave = Math.sin(cyclePhase * Math.PI * 2);

  const basePelvisHeight = meta.category === 'biped' ? 0.96 : meta.category === 'quadruped' ? 0.78 : 0.42;
  const crouchDrop = params.gait_preset === 'BIPED_SNEAK' ? -0.14 : 0;
  const pelvisZ =
    params.ground_level +
    basePelvisHeight +
    crouchDrop +
    params.hip_height_offset +
    params.hip_bob * bobWave +
    hipNoiseZ;

  const pelvisSwayY = params.hip_sway * swayWave;
  const torsoPitchRad = (params.torso_lean_deg * Math.PI) / 180 + hipNoisePitch;
  const hipTwistRad = 0.14 * params.hip_twist_amount * Math.cos(cyclePhase * Math.PI * 2);
  const chestTwistRad = -0.16 * params.chest_twist_amount * Math.cos(cyclePhase * Math.PI * 2);
  const armBase = 0.42 * params.arm_swing_amount * Math.cos(cyclePhase * Math.PI * 2);
  const elbowBendRad = (params.elbow_bend_deg * Math.PI) / 180;

  const feet: FootKinematicState[] = meta.phases.map((basePhase, idx) => {
    const side: 'L' | 'R' = idx % 2 === 0 ? 'L' : 'R';
    const row = meta.footCount === 2 ? 0 : Math.floor(idx / 2);

    // Apply live gait asymmetry (shifts right-side stride & lift asymmetrically, matching FootWork v2.1)
    const asym = Math.max(-0.5, Math.min(0.5, params.gait_asymmetry));
    const sideFactor = side === 'R' ? 1.0 + asym * 0.45 : 1.0 - asym * 0.2;
    const phaseShift = side === 'R' ? asym * 0.12 : 0;

    const u = ((cyclePhase + basePhase + phaseShift) % 1 + 1) % 1;
    const footStride = effectiveStride * Math.max(0.4, sideFactor);
    const footLift = effectiveStepHeight * Math.max(0.35, sideFactor);

    const sample = evalFootCycleOffset(u, meta.duty, footStride, footLift, meta.pitchAmp);
    // Keep foot strictly planted (zero slide) during stance, add organic variation only in swing
    const swingNoiseZ = sample.inStance
      ? 0
      : noiseAmp * 0.018 * deterministicOrganicNoise(timeSec, params.organic_seed, 10 + idx);

    const rowAnchorX =
      meta.footCount === 2 ? 0 : meta.footCount === 4 ? (row === 0 ? 0.52 : -0.52) : (1 - row) * 0.48;

    const forwardX = rowAnchorX + sample.forwardOff;
    const heightZ = Math.max(
      params.ground_level + params.foot_z_offset,
      params.ground_level + params.foot_z_offset + sample.liftZ + swingNoiseZ
    );

    return {
      index: idx,
      label: meta.footLabels[idx] || `Foot.${idx}`,
      side,
      row,
      phase: u,
      inStance: sample.inStance,
      forwardX,
      heightZ,
      pitchRad: sample.pitchRad,
      worldX: travelDistance + forwardX,
    };
  });

  return {
    cyclePhase,
    travelDistance,
    effectiveStride,
    effectiveStepHeight,
    effectiveDuty: meta.duty,
    pelvisX: travelDistance,
    pelvisZ,
    pelvisSwayY,
    torsoPitchRad,
    hipTwistRad,
    chestTwistRad,
    leftArmSwingRad: -armBase,
    rightArmSwingRad: armBase,
    elbowBendRad,
    feet,
  };
}

/** Export JSON directly compatible with FootWork Walk Path v2.1.0 Import Preset operator */
export function exportBlenderPresetJson(params: GaitSetupParams): string {
  const payload = {
    format: 'footwork_preset_v2',
    version: '2.1.0',
    params: {
      gait_preset: params.gait_preset,
      walk_speed_mps: Number(params.walk_speed_mps.toFixed(3)),
      stride_scale: Number(params.stride_scale.toFixed(3)),
      step_height: Number(params.step_height.toFixed(3)),
      hip_bob: Number(params.hip_bob.toFixed(4)),
      hip_sway: Number(params.hip_sway.toFixed(4)),
      torso_lean_deg: Number(params.torso_lean_deg.toFixed(2)),
      arm_swing_amount: Number(params.arm_swing_amount.toFixed(3)),
      hip_twist_amount: Number(params.hip_twist_amount.toFixed(3)),
      chest_twist_amount: Number(params.chest_twist_amount.toFixed(3)),
      elbow_bend_deg: Number(params.elbow_bend_deg.toFixed(2)),
      ground_level: Number(params.ground_level.toFixed(3)),
      foot_z_offset: Number(params.foot_z_offset.toFixed(4)),
      hip_height_offset: Number(params.hip_height_offset.toFixed(4)),
      stride_scale_live: Number(params.stride_scale_live.toFixed(3)),
      step_height_scale_live: Number(params.step_height_scale_live.toFixed(3)),
      gait_asymmetry: Number(params.gait_asymmetry.toFixed(3)),
      organic_noise: Number(params.organic_noise.toFixed(3)),
      organic_seed: Math.round(params.organic_seed),
      treadmill_preview: Boolean(params.treadmill_preview),
      realtime_preview_mode: params.realtime_preview_mode,
      preview_window_radius: Math.round(params.preview_window_radius),
    },
  };
  return JSON.stringify(payload, null, 2);
}

export function parseBlenderPresetJson(
  rawJson: string,
  base: GaitSetupParams
): { ok: true; params: GaitSetupParams; appliedCount: number } | { ok: false; error: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return { ok: false, error: 'Invalid JSON syntax.' };
  }
  if (!parsed || typeof parsed !== 'object') {
    return { ok: false, error: 'Preset root must be a JSON object.' };
  }
  const obj = parsed as Record<string, unknown>;
  const paramsObj = (obj.params && typeof obj.params === 'object'
    ? obj.params
    : obj) as Record<string, unknown>;

  if (obj.format && obj.format !== 'footwork_preset_v2') {
    return { ok: false, error: `Unsupported preset format "${String(obj.format)}". Expected "footwork_preset_v2".` };
  }

  const next: GaitSetupParams = { ...base };
  let appliedCount = 0;

  if (typeof paramsObj.gait_preset === 'string' && paramsObj.gait_preset in GAIT_PRESET_MAP) {
    next.gait_preset = paramsObj.gait_preset as GaitPresetId;
    appliedCount++;
  }
  if (
    paramsObj.realtime_preview_mode === 'FULL_RANGE' ||
    paramsObj.realtime_preview_mode === 'PLAYBACK_WINDOW'
  ) {
    next.realtime_preview_mode = paramsObj.realtime_preview_mode;
    appliedCount++;
  }
  if (typeof paramsObj.treadmill_preview === 'boolean') {
    next.treadmill_preview = paramsObj.treadmill_preview;
    appliedCount++;
  }

  const numericKeys: Array<keyof GaitSetupParams> = [
    'walk_speed_mps',
    'stride_scale',
    'step_height',
    'hip_bob',
    'hip_sway',
    'torso_lean_deg',
    'arm_swing_amount',
    'hip_twist_amount',
    'chest_twist_amount',
    'elbow_bend_deg',
    'ground_level',
    'foot_z_offset',
    'hip_height_offset',
    'stride_scale_live',
    'step_height_scale_live',
    'gait_asymmetry',
    'organic_noise',
    'organic_seed',
    'preview_window_radius',
  ];

  for (const key of numericKeys) {
    const val = paramsObj[key];
    if (typeof val === 'number' && Number.isFinite(val)) {
      (next as unknown as Record<string, number>)[key] = val;
      appliedCount++;
    }
  }

  if (appliedCount === 0) {
    return { ok: false, error: 'No recognized FootWork preset parameters found in JSON.' };
  }

  return { ok: true, params: next, appliedCount };
}
