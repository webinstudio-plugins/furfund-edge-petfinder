// Type-only imports follow the staged schema without bundling model bytes in JS.
import type urgency from '../../public/models/model1_urgency_gbdt.json'
import type vision from '../../public/models/model2_pawpularity_vision.json'
import type guard from '../../public/models/model3_antibot_guard.json'
import type metrics from '../../public/models/summary_metrics.json'

export type FlatTree = { f: number[]; t: number[]; l: number[]; r: number[]; v: number[] }
export type SummaryMetrics = typeof metrics
export type Model1Bundle = Omit<typeof urgency, 'state_stats'> & {
  state_stats: Record<string, { name: string; count: number; long_stay_rate: number }>
}
export type Target = keyof typeof vision.stage2a_diagnostics
export type Model2Bundle = Omit<typeof vision, 'stage2a_targets' | 'stage2a_diagnostics'> & {
  stage2a_targets: Target[]
  stage2a_diagnostics: Record<
    Target,
    { logistic_weights: number[]; logistic_bias: number } & (
      | { model_type: 'logistic_l2' }
      | {
          model_type: 'logistic_gbdt_blend'
          blend_weight_logistic: number
          blend_weight_gbdt: number
          trees: FlatTree[]
        }
    )
  >
}
export type Model3Bundle = typeof guard
export type Models = { m1: Model1Bundle; m2: Model2Bundle; m3: Model3Bundle; summary: SummaryMetrics }
export type Model1ProfileInput = {
  Type: number
  Age: number
  Breed1: number
  Breed2: number
  Gender: number
  Color1: number
  Color2: number
  Color3: number
  MaturitySize: number
  FurLength: number
  Vaccinated: number
  Dewormed: number
  Sterilized: number
  Health: number
  Quantity: number
  Fee: number
  State: number
  PhotoAmt: number
  VideoAmt: number
  Description?: string | null
}
export type CounterfactualToggles = {
  photoBoostTo5: boolean
  enrichStory: boolean
  completeDeworming: boolean
  verifyMedicalRecords: boolean
}
export type Milestone = { name: string; costRm: number }
export type UrgencyPrediction = {
  features: number[]
  rawLogit: number
  longStayProb: number
  expectedStayDays: number
  urgencyTier: 'Critical' | 'Elevated' | 'Moderate' | 'Low'
  monthlyFoodRm: number
  expectedTotalStayFoodRm: number
  careMilestones: Milestone[]
  totalCareGapRm: number
  latencyMs: number
}
export type Twin = Model2Bundle['shelter_twin_prototypes'][number] & { cosine: number }
export type VisionPrediction = {
  features42: number[]
  stage2aProbs: Record<Target, number>
  pawpularityGbdt: number
  pawpularityRidge: number
  pawpularity: number
  percentile: number
  shelterTwin: Twin
  coachingTips: string[]
  latencyMs: number
}
export type GuardPrediction = {
  rawLogit: number
  botProb: number
  decision: 'BLOCK' | 'CHALLENGE' | 'ALLOW'
  topRiskDrivers: string[]
  latencyMs: number
}
