import { it, expect } from 'vitest'
import { evalFlatTree, sigmoid } from '../src/ml/gbdt'
import { extractModel1Features, predictModel1, simulateCounterfactuals } from '../src/ml/model1Urgency'
import { computeSimplePHash, extractVision42FromRgb128 } from '../src/ml/model2Vision'
import { predictModel3, runBotFarmStressTest } from '../src/ml/model3AntiBot'
import { pets } from '../src/pets'
import m1 from '../public/models/model1_urgency_gbdt.json'
import m3 from '../public/models/model3_antibot_guard.json'

it('takes the left branch on equality and clamps sigmoid input', () => {
  const tree = { f: [0, -1, -1], t: [0.5, 0, 0], l: [1, -1, -1], r: [2, -1, -1], v: [0, 4, 6] }
  expect(evalFlatTree(tree, [0.5])).toBe(4)
  expect(evalFlatTree(tree, [0.500001])).toBe(6)
  expect(sigmoid(-1000)).toEqual(sigmoid(-40))
})
it('counts Unicode code points for length and repeated lexicon hits for sentiment', () => {
  const x = extractModel1Features(
    { ...pets[0].profile, Description: '  Happy happy 🐾 stray  ' },
    m1.lexicons,
  )
  expect(x.slice(34)).toEqual([Math.log1p(19), 3, 1, 0, 1, 0.25])
})
it('applies each age cut point exactly once', () => {
  for (const [band, ages] of [
    [0, 3],
    [4, 12],
    [13, 47],
    [48, 240],
  ].entries()) {
    for (const Age of ages) {
      const x = extractModel1Features({ ...pets[0].profile, Age }, m1.lexicons)
      expect(x.slice(2, 6)).toEqual([0, 1, 2, 3].map((i) => Number(i === band)))
    }
  }
})
it('prices serious cat care, verifies uncertain records, and keeps story changes separate', () => {
  const rec = { ...pets[2].profile, Health: 3 }
  const copy = { ...rec }
  const p = predictModel1(rec, m1)
  expect(p.careMilestones.map((m) => m.costRm)).toEqual([15, 40, 110, 380, 25, 8])
  expect(p.monthlyFoodRm).toBe(55)
  const flags = {
    photoBoostTo5: false,
    enrichStory: false,
    completeDeworming: false,
    verifyMedicalRecords: true,
  }
  const result = simulateCounterfactuals(rec, flags, m1)
  const verified = predictModel1({ ...rec, Vaccinated: 1, Dewormed: 1 }, m1)
  expect(result.interventionCostRm).toBe(25)
  expect(result.counterfactual.longStayProb).toBe(verified.longStayProb)
  expect(result.counterfactual.expectedStayDays).toBe(verified.expectedStayDays)
  const enriched = simulateCounterfactuals(
    rec,
    { ...flags, verifyMedicalRecords: false, enrichStory: true },
    m1,
  )
  expect(enriched.interventionCostRm).toBe(0)
  expect(rec).toEqual(copy)
})
it('handles flat images and detects coarse changes to a duplicate photo', () => {
  const pixels = new Uint8Array(128 * 128 * 3)
  const f = extractVision42FromRgb128(pixels, 800, 1)
  expect(f.every(Number.isFinite)).toBe(true)
  expect([f[6], f[16], f[21], f[22], f[23], f[36], f[39], f[40]]).toEqual([1, 1, 0, 0, 1, 1, 1, 4])
  pixels.fill(255, 0, pixels.length / 2)
  expect(computeSimplePHash(pixels)).toBe('ffffffff00000000')
  expect(() => extractVision42FromRgb128(new Uint8Array(100), 0, 0)).toThrow()
})
it('includes the boundary in each guard threshold', () => {
  const row = Array(12).fill(0)
  const p = predictModel3(row, m3).botProb
  const threshold = (strict: number, soft: number) =>
    predictModel3(row, {
      ...m3,
      decision_thresholds: { strict_block_1pct_donor_fpr: strict, soft_challenge_threshold: soft },
    }).decision
  expect(threshold(p, p)).toBe('BLOCK')
  expect(threshold(1, p)).toBe('CHALLENGE')
  expect(threshold(1, 1)).toBe('ALLOW')
})
it('credits only organic approvals and strictly blocked synthetic leakage', () => {
  const result = runBotFarmStressTest(m3, 2026)
  const blocks = result.sessions.filter((s) => s.isBot && s.decision === 'BLOCK')
  const passes = result.sessions.filter((s) => !s.isBot && s.decision === 'ALLOW')
  expect(result.protectedRm).toBe(blocks.length * 1.5)
  expect(result.unlockedRm).toBe(passes.length * 1.5)
})
