import { readFileSync } from 'node:fs'
import { inflateSync } from 'node:zlib'
import { createHash } from 'node:crypto'
import { describe, it, expect } from 'vitest'
import type { Model1Bundle, Model2Bundle, Model3Bundle } from '../src/ml/types'
import { extractModel1Features, predictModel1, simulateCounterfactuals } from '../src/ml/model1Urgency'
import {
  extractVision42FromRgb128,
  predictModel2FromRgb128,
  computeSimplePHash,
} from '../src/ml/model2Vision'
import { predictModel3, generateBotFarmWave, runBotFarmStressTest } from '../src/ml/model3AntiBot'

const read = <T>(file: string): T => JSON.parse(readFileSync(file, 'utf8'))
const data = read<typeof import('./fixtures/parity_vectors.json')>('tests/fixtures/parity_vectors.json')
const m1 = read<Model1Bundle>('public/models/model1_urgency_gbdt.json')
const m2 = read<Model2Bundle>('public/models/model2_pawpularity_vision.json')
const m3 = read<Model3Bundle>('public/models/model3_antibot_guard.json')
function near(actual: number, expected: number, label = 'score') {
  expect(Math.abs(actual - expected), label + ' ' + actual + ' vs ' + expected).toBeLessThan(1e-6)
}
function vector(actual: number[], expected: number[], names: string[], size: number) {
  expect(actual).toHaveLength(size)
  expect(expected).toHaveLength(size)
  actual.forEach((x, i) => near(x, expected[i], names[i]))
}
describe('Python parity', () => {
  it('includes all 25 synthetic vectors', () =>
    expect([data.model1_cases.length, data.model2_cases.length, data.model3_cases.length]).toEqual([
      10, 5, 10,
    ]))
  it.each(data.model1_cases)('urgency · $label', (v) => {
    vector(extractModel1Features(v.input, m1.lexicons), v.features, m1.features, 40)
    const p = predictModel1(v.input, m1)
    near(p.rawLogit, v.raw_logit)
    near(p.longStayProb, v.urgency_prob)
    near(p.expectedStayDays, v.expected_stay_days)
  })
  it.each(data.model2_cases)('vision · $label', (v) => {
    const rgb = inflateSync(Buffer.from(v.rgb128_zlib_b64, 'base64'))
    expect(createHash('sha256').update(rgb).digest('hex')).toBe(v.rgb128_sha256)
    vector(extractVision42FromRgb128(rgb, v.orig_w, v.orig_h), v.features_42, m2.features_42, 42)
    const p = predictModel2FromRgb128(rgb, v.orig_w, v.orig_h, m2)
    expect(m2.stage2a_targets).toHaveLength(6)
    for (const t of m2.stage2a_targets) near(p.stage2aProbs[t], v.stage2a_probs[t], t)
    near(p.pawpularityGbdt, v.pawpularity_gbdt)
    near(p.pawpularityRidge, v.pawpularity_ridge)
    near(p.pawpularity, v.pawpularity_pred)
    expect(p.shelterTwin.id).toBe(v.matched_shelter_twin_id)
    near(p.shelterTwin.cosine, v.matched_shelter_twin_cosine)
    expect(computeSimplePHash(rgb)).toMatch(/^[0-9a-f]{16}$/)
  })
  it.each(data.model3_cases)('guard · $label', (v) => {
    const p = predictModel3(v.features, m3)
    near(p.rawLogit, v.raw_logit)
    near(p.botProb, v.bot_prob)
    expect(p.decision).toBe(v.decision)
  })
})
const senior = { ...data.model1_cases[0].input, Description: '', Fee: -10 }
const toggles = {
  photoBoostTo5: true,
  enrichStory: false,
  completeDeworming: false,
  verifyMedicalRecords: false,
}
it.each([senior, { ...senior, Age: 0, Type: 2 }, { ...senior, Age: 240 }])(
  'valid stay for age $Age',
  (rec) => {
    const p = predictModel1(rec, m1)
    expect(p.longStayProb).toBeGreaterThan(0)
    expect(p.longStayProb).toBeLessThan(1)
    expect(p.expectedStayDays).toBeGreaterThanOrEqual(1)
    expect(p.expectedStayDays).toBeLessThanOrEqual(150)
  },
)
it('reduces predicted days and risk from zero to five photos', () => {
  const s = simulateCounterfactuals(senior, toggles, m1)
  expect(s.deltaDays).toBeLessThan(0)
  expect(s.deltaProbPp).toBeLessThan(0)
  expect(s.interventionCostRm).toBe(8)
  expect(s.base.totalCareGapRm).toBe(418)
})
it('skips unnecessary medical costs and never mutates intake', () => {
  const rec = { ...senior, Dewormed: 1, Vaccinated: 2 }
  const s = simulateCounterfactuals(
    rec,
    { ...toggles, photoBoostTo5: false, completeDeworming: true, verifyMedicalRecords: true },
    m1,
  )
  expect(s.interventionCostRm).toBe(0)
  expect(s.deltaDays).toBe(0)
  expect(s.rmPerDaySaved).toBeNull()
  expect(rec.Vaccinated).toBe(2)
})
it('scores a deterministic 50-session wave at the strict block threshold', () => {
  expect(generateBotFarmWave(42)).toEqual(generateBotFarmWave(42))
  const s = runBotFarmStressTest(m3, 42)
  expect(s.sessions).toHaveLength(50)
  expect(s.breakdown.map((x) => x.count)).toEqual([20, 8, 6, 6, 5, 5])
  expect(s.botRecallPct).toBeGreaterThanOrEqual(85)
  expect(s.organicFprPct).toBeLessThanOrEqual(10)
  expect(s.latencyMs).toBeLessThan(50)
})
