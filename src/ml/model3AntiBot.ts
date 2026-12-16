import { clamp, evalFlatTrees, sigmoid } from './gbdt'
import type { GuardPrediction, Model3Bundle } from './types'

// One-feature substitutions against a typical organic session measure local risk sensitivity.
const reference = [42, 2.75, 0.5, 0.56, 0, 4, 0.38, 80, 0, 2, 0.03, 0]
export function predictModel3(features12: number[], bundle: Model3Bundle): GuardPrediction {
  const start = performance.now()
  if (features12.length !== 12 || !features12.every(Number.isFinite))
    throw new Error('Expected 12 finite session metrics')
  const {
    classifier: { trees },
    decision_thresholds: t,
  } = bundle
  const rawLogit = evalFlatTrees(trees, features12),
    botProb = sigmoid(rawLogit)
  const decision =
    botProb >= t.strict_block_1pct_donor_fpr
      ? 'BLOCK'
      : botProb >= t.soft_challenge_threshold
        ? 'CHALLENGE'
        : 'ALLOW'
  const row = features12.slice()
  const topRiskDrivers = bundle.features
    .map((feature, i) => {
      row[i] = reference[i]
      const impact = rawLogit - evalFlatTrees(trees, row)
      row[i] = features12[i]
      return { feature, impact }
    })
    .filter((d) => d.impact > 1e-8)
    .sort((a, b) => b.impact - a.impact)
    .slice(0, 3)
    .map((d) => d.feature)
  return { rawLogit, botProb, decision, topRiskDrivers, latencyMs: performance.now() - start }
}

const counts = {
  organic_pet_lover: 20,
  headless_click_farm: 8,
  burst_replay_script: 6,
  duplicate_photo_farmer: 6,
  proxy_rotated_fast_clicker: 5,
  inhuman_timing_form_filler: 5,
}
type Archetype = keyof typeof counts
const names = Object.keys(counts) as Archetype[]

function mulberry32(seed: number) {
  return () => {
    let t = (seed = (seed + 0x6d2b79f5) | 0)
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

// In-memory synthetic vectors only. Sampling parameters mirror generate_antibot_benchmark.
export function generateBotFarmWave(waveSeed: number, count = 50) {
  const random = mulberry32(waveSeed)
  const gaussian = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random())
  const normal = (m: number, s: number, lo = -Infinity, hi = Infinity) =>
    clamp(m + s * gaussian(), lo, hi)
  const log = (median: number, s: number, lo: number, hi: number) =>
    clamp(median * Math.exp(s * gaussian()), lo, hi)
  function gamma(a: number) {
    const d = a - 1 / 3,
      c = 1 / Math.sqrt(9 * d)
    while (true) {
      const z = gaussian(),
        v = (1 + c * z) ** 3
      if (v > 0 && Math.log(random()) < 0.5 * z * z + d * (1 - v + Math.log(v))) return d * v
    }
  }
  function beta(a: number, b: number, lo: number, hi: number) {
    const x = gamma(a)
    return clamp(x / (x + gamma(b)), lo, hi)
  }
  function poisson(m: number) {
    let p = random(),
      k = 0
    while (p > Math.exp(-m)) {
      p *= random()
      k++
    }
    return k
  }
  const chance = (p: number) => Number(random() < p)
  function choice(...weights: number[]) {
    let u = random()
    for (let i = 0; i < weights.length; i++) if ((u -= weights[i]) < 0) return i
    return weights.length
  }
  function sample(name: Archetype) {
    switch (name) {
      case 'organic_pet_lover': {
        const sub = choice(0.75, 0.15),
          fast = sub === 1,
          night = sub === 2,
          dwell = fast ? log(12, 0.55, 2, 400) : log(42, 0.7, 2, 400)
        return [
          dwell,
          normal(fast ? 2.3 : 2.75, 0.75, 0.25, 5),
          normal(0.5, 0.24, 0.04, 1.8),
          beta(3.2, 2.5, 0.02, 1),
          night ? choice(0.45, 0.4) : choice(0.9, 0.08),
          clamp(gamma(2.2) * 1.8 + (fast ? 4 : 0), 0.3, 28),
          normal(0.38, 0.18, 0.02, 0.95),
          log(80, 0.55, 8, 900),
          chance(0.08),
          Math.min(25, poisson(2.4) + (fast ? poisson(2.5) : 0)),
          Math.min(2, (poisson(1.2) + 0.2) / dwell),
          night ? normal(2, 0.9) : gaussian(),
        ]
      }
      case 'headless_click_farm':
        return [
          log(5.5, 0.75, 0.5, 55),
          normal(0.95, 0.6, 0, 3.2),
          normal(0.22, 0.15, 0.01, 0.9),
          beta(1.3, 4.8, 0, 0.92),
          choice(0.4, 0.25, 0.15, 0.12),
          normal(15, 6, 2, 50),
          normal(0.16, 0.12, 0, 0.65),
          log(48, 0.6, 4, 450),
          chance(0.68),
          normal(9, 4, 1, 30),
          normal(0.55, 0.35, 0.03, 2.5),
          normal(1.2, 1.2),
        ]
      case 'burst_replay_script':
        return [
          log(14, 0.65, 1.5, 90),
          normal(2.2, 0.7, 0.2, 4.2),
          normal(0.14, 0.1, 0.005, 0.65),
          beta(2.4, 2.8, 0.02, 0.98),
          choice(0.6, 0.2, 0.12),
          normal(18.5, 6.5, 4, 55),
          normal(0.32, 0.16, 0.02, 0.85),
          log(70, 0.5, 8, 500),
          chance(0.14),
          normal(12.5, 4, 3, 35),
          normal(0.75, 0.35, 0.05, 2.8),
          normal(1.6, 1.2),
        ]
      case 'duplicate_photo_farmer':
        return [
          log(34, 0.6, 5, 220),
          normal(2.75, 0.65, 0.6, 4.8),
          normal(0.48, 0.2, 0.08, 1.4),
          beta(3, 2.5, 0.05, 0.98),
          [1, 2, 3, 4, 6][choice(0.1, 0.28, 0.28, 0.2)],
          normal(5.8, 2.6, 1, 18),
          normal(0.065, 0.045, 0.005, 0.25),
          log(82, 0.5, 12, 600),
          chance(0.08),
          Math.min(14, poisson(3.2)),
          normal(0.32, 0.18, 0.03, 1.4),
          normal(0.3, 1.1),
        ]
      case 'proxy_rotated_fast_clicker':
        return [
          log(16, 0.55, 2.5, 85),
          normal(1.55, 0.55, 0.2, 3.5),
          normal(0.32, 0.16, 0.03, 1),
          beta(1.4, 4.5, 0, 0.85),
          choice(0.78, 0.16),
          normal(11, 3.8, 2.5, 30),
          normal(0.34, 0.16, 0.04, 0.85),
          log(78, 0.48, 12, 480),
          chance(0.12),
          normal(7.5, 2.8, 1, 22),
          normal(0.34, 0.2, 0.02, 1.5),
          normal(2.6, 1),
        ]
      case 'inhuman_timing_form_filler':
        return [
          log(28, 0.55, 4, 160),
          normal(2.3, 0.68, 0.4, 4.4),
          normal(0.045, 0.032, 0.002, 0.18),
          beta(2.8, 2.6, 0.05, 0.98),
          choice(0.85, 0.12),
          normal(6.5, 2.8, 1.2, 20),
          normal(0.36, 0.17, 0.03, 0.9),
          log(16, 0.45, 2, 95),
          chance(0.1),
          Math.min(15, poisson(3.5)),
          normal(0.18, 0.12, 0.01, 1),
          normal(0.4, 1.1),
        ]
    }
  }
  let cumulative = 0
  const sessions = names.flatMap((archetype) => {
    const from = Math.round((cumulative * count) / 50)
    cumulative += counts[archetype]
    return Array.from({ length: Math.round((cumulative * count) / 50) - from }, () => ({
      archetype,
      isBot: archetype !== 'organic_pet_lover',
      features: sample(archetype),
    }))
  })
  for (let i = sessions.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1))
    ;[sessions[i], sessions[j]] = [sessions[j], sessions[i]]
  }
  return sessions
}

export function runBotFarmStressTest(bundle: Model3Bundle, waveSeed: number) {
  const wave = generateBotFarmWave(waveSeed)
  const start = performance.now()
  const sessions = wave.map((session) => ({ ...session, ...predictModel3(session.features, bundle) }))
  const latencyMs = performance.now() - start
  const breakdown = names.map((archetype) => {
    const group = sessions.filter((s) => s.archetype === archetype)
    const blocked = group.filter((s) => s.decision === 'BLOCK').length
    return { archetype, count: group.length, blocked, ratePct: (100 * blocked) / group.length }
  })
  const caught = sessions.filter((s) => s.isBot && s.decision === 'BLOCK').length
  const approved = sessions.filter((s) => !s.isBot && s.decision === 'ALLOW').length
  return {
    sessions,
    breakdown,
    botRecallPct: (100 * caught) / 30,
    organicFprPct: breakdown[0].ratePct,
    protectedRm: caught * 1.5,
    unlockedRm: approved * 1.5,
    latencyMs,
  }
}
