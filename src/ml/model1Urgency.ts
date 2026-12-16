import { clamp, evalFlatTrees, sigmoid } from './gbdt'
import type {
  Model1Bundle,
  Model1ProfileInput,
  CounterfactualToggles,
  Milestone,
  UrgencyPrediction,
} from './types'

export function extractModel1Features(
  rec: Model1ProfileInput,
  lexicons: Model1Bundle['lexicons'],
): number[] {
  const {
    Type,
    Breed1,
    Breed2,
    Gender,
    Color1,
    Color2,
    Color3,
    MaturitySize,
    FurLength,
    Vaccinated: v,
    Dewormed: d,
    Sterilized: s,
    Health,
    State,
  } = rec
  const age = Math.max(0, rec.Age),
    fee = Math.max(0, rec.Fee),
    photos = Math.max(0, rec.PhotoAmt)
  const desc = String(rec.Description ?? '').trim()
  const words = desc.toLowerCase().match(/[a-z]+/g) ?? []
  const hits = (lex: string[]) => {
    const dict = new Set(lex)
    return words.filter((w) => dict.has(w)).length
  }
  const pos = hits(lexicons.positive),
    neg = hits(lexicons.negative)
  const preventive = +(v === 1) + +(d === 1)
  return [
    Type === 2,
    Math.log1p(age),
    age <= 3,
    age >= 4 && age <= 12,
    age >= 13 && age <= 47,
    age >= 48,
    Breed1 === 307 || Breed2 > 0,
    Type === 1 && Breed1 !== 307 && Breed2 === 0 && Breed1 > 0,
    Breed2 > 0,
    Gender === 2,
    Gender === 3,
    Color1 === 1,
    [Color1, Color2, Color3].filter((x) => x > 0).length,
    MaturitySize,
    FurLength,
    v === 1,
    v === 3,
    d === 1,
    d === 3,
    s === 1,
    s === 3,
    preventive,
    preventive + Number(s === 1),
    [v, d, s].filter((x) => x === 3).length,
    Health - 1,
    Math.log1p(Math.max(1, rec.Quantity)),
    Math.log1p(fee),
    fee === 0,
    State === 41326,
    State === 41401,
    State === 41326 || State === 41401,
    Math.log1p(photos),
    photos === 0,
    rec.VideoAmt > 0,
    Math.log1p([...desc].length),
    words.length,
    hits(lexicons.urgent) > 0,
    hits(lexicons.medical) > 0,
    hits(lexicons.personality) > 0,
    (pos - neg) / (pos + neg + 1),
  ].map(Number)
}

function score(row: number[], { urgency_classifier: c, stay_days_regressor: r }: Model1Bundle) {
  const rawLogit = evalFlatTrees(c.trees, row)
  return {
    rawLogit,
    longStayProb: sigmoid(c.platt_a * rawLogit + c.platt_b),
    expectedStayDays: clamp(evalFlatTrees(r.trees, row), r.clip_min, r.clip_max),
  }
}

export function predictModel1(rec: Model1ProfileInput, bundle: Model1Bundle): UrgencyPrediction {
  const start = performance.now()
  const features = extractModel1Features(rec, bundle.lexicons)
  const result = score(features, bundle),
    p = result.longStayProb
  const { monthly_food_litter_rm: food, milestones_rm: m } = bundle.care_cost_schedule
  const cat = rec.Type === 2
  const monthlyFoodRm = cat
    ? food.cat
    : rec.MaturitySize <= 1
      ? food.dog_small
      : rec.MaturitySize === 2
        ? food.dog_medium
        : food.dog_large
  const expectedTotalStayFoodRm = (monthlyFoodRm * result.expectedStayDays) / 30
  const careMilestones: Milestone[] = []
  const add = (name: string, costRm: number) => careMilestones.push({ name, costRm })
  if (rec.Dewormed !== 1) add('Deworming', m.deworming)
  if (rec.Vaccinated !== 1) add('Core Vaccine', m.core_vaccine)
  if (rec.Sterilized !== 1) add('Spay/Neuter', cat ? m.spay_neuter_cat : m.spay_neuter_dog)
  if (rec.Health > 1)
    add('Vet Injury Care', rec.Health === 2 ? m.minor_injury_vet : m.serious_injury_vet)
  add('14-Day Kibble Pack', m.kibble_14d_pack)
  if (rec.PhotoAmt < 5) add('PawStudio Photo Boost', m.studio_photo_boost)
  // The kibble milestone funds part of the food budget. Keep the two ledgers separate.
  return {
    ...result,
    features,
    urgencyTier: p >= 0.48 ? 'Critical' : p >= 0.3 ? 'Elevated' : p >= 0.18 ? 'Moderate' : 'Low',
    monthlyFoodRm,
    expectedTotalStayFoodRm,
    careMilestones,
    totalCareGapRm: careMilestones.reduce((a, b) => a + b.costRm, 0),
    latencyMs: performance.now() - start,
  }
}

export function simulateCounterfactuals(
  rec: Model1ProfileInput,
  toggles: CounterfactualToggles,
  bundle: Model1Bundle,
) {
  const base = predictModel1(rec, bundle),
    next = { ...rec }
  let interventionCostRm = 0
  if (toggles.photoBoostTo5) {
    next.PhotoAmt = Math.max(5, rec.PhotoAmt)
    interventionCostRm += bundle.care_cost_schedule.milestones_rm.studio_photo_boost
  }
  if (toggles.completeDeworming && rec.Dewormed !== 1) {
    next.Dewormed = 1
    interventionCostRm += bundle.care_cost_schedule.milestones_rm.deworming
  }
  if (toggles.verifyMedicalRecords && (rec.Vaccinated === 3 || rec.Dewormed === 3)) {
    if (rec.Vaccinated === 3) next.Vaccinated = 1
    if (rec.Dewormed === 3) next.Dewormed = 1
    interventionCostRm += 25
  }
  const x = extractModel1Features(next, bundle.lexicons)
  if (toggles.enrichStory && (x[34] < Math.log1p(60) || !x[37] || !x[38])) {
    x[34] = Math.max(x[34], Math.log1p(280))
    x[35] = Math.max(x[35], 48)
    x[37] = x[38] = 1
    x[39] = Math.max(x[39], 0.65)
  }
  const counterfactual = score(x, bundle)
  const deltaDays = counterfactual.expectedStayDays - base.expectedStayDays,
    daysSaved = Math.max(0, -deltaDays)
  return {
    base,
    counterfactual,
    deltaProbPp: 100 * (counterfactual.longStayProb - base.longStayProb),
    deltaDays,
    daysSaved,
    interventionCostRm,
    rmPerDaySaved: daysSaved ? interventionCostRm / daysSaved : null,
  }
}
