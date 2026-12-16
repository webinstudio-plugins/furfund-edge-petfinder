import { useState } from 'react'
import { BookHeart, ClipboardList, FlaskConical, HeartPulse } from 'lucide-react'
import type { Model1Bundle, Model1ProfileInput, CounterfactualToggles } from '../ml/types'
import { simulateCounterfactuals } from '../ml/model1Urgency'
import { pets, type Pet } from '../pets'
import { Meter, Num, SectionTitle, Split, Stat, pct, rm, signed } from './UI'

const interventions: Record<keyof CounterfactualToggles, [string, number]> = {
  photoBoostTo5: ['PawStudio 5-Photo Boost', 8],
  enrichStory: ['Enrich Rescue Story', 0],
  completeDeworming: ['Complete Deworming', 15],
  verifyMedicalRecords: ['Verify Medical Records', 25],
}
const defaults = {
  photoBoostTo5: false,
  enrichStory: false,
  completeDeworming: false,
  verifyMedicalRecords: false,
}
const medical = ['Yes', 'No', 'Unsure']
type Field = Exclude<keyof Model1ProfileInput, 'Description'>
function Profile({
  bundle,
  rec,
  change,
}: {
  bundle: Model1Bundle
  rec: Model1ProfileInput
  change: (p: Model1ProfileInput) => void
}) {
  function select(key: Field, label: string, options: string[]) {
    return (
      <label>
        {label}
        <select value={rec[key]} onChange={(e) => change({ ...rec, [key]: Number(e.target.value) })}>
          {options.map((v, i) => (
            <option key={v} value={i + 1}>
              {v}
            </option>
          ))}
        </select>
      </label>
    )
  }
  function number(key: Field, label: string, max: number, min = 0) {
    return (
      <label>
        {label}
        <input
          type="number"
          min={min}
          max={max}
          value={rec[key]}
          onFocus={(e) => e.target.select()}
          onChange={(e) =>
            change({ ...rec, [key]: Math.min(max, Math.max(min, Math.floor(Number(e.target.value)))) })
          }
        />
      </label>
    )
  }
  const breed = rec.Breed2 ? 'Second breed' : rec.Breed1 === 307 ? 'Mixed' : 'Purebred'
  return (
    <section className="card stack">
      <SectionTitle icon={ClipboardList} tag={<span className="eyebrow">40 features</span>}>
        Rescue profile
      </SectionTitle>
      <div className="formGrid">
        {select('Type', 'Species', ['Dog', 'Cat'])}
        {number('Age', 'Age in months', 600)}
        {select('Gender', 'Gender', ['Male', 'Female', 'Mixed'])}
        <label>
          Breed
          <select
            value={breed}
            onChange={(e) =>
              change({
                ...rec,
                Breed1: e.target.value === 'Mixed' ? 307 : rec.Type === 1 ? 141 : 266,
                Breed2: e.target.value === 'Second breed' ? 307 : 0,
              })
            }
          >
            <option>Mixed</option>
            <option>Purebred</option>
            <option>Second breed</option>
          </select>
        </label>
        <label>
          Black coat
          <select
            value={rec.Color1 === 1 ? 'Yes' : 'No'}
            onChange={(e) => change({ ...rec, Color1: e.target.value === 'Yes' ? 1 : 2 })}
          >
            <option>Yes</option>
            <option>No</option>
          </select>
        </label>
        <label>
          Coat colours
          <select
            value={1 + Number(!!rec.Color2) + Number(!!rec.Color3)}
            onChange={(e) =>
              change({
                ...rec,
                Color2: +e.target.value > 1 ? 5 : 0,
                Color3: +e.target.value > 2 ? 7 : 0,
              })
            }
          >
            <option>1</option>
            <option>2</option>
            <option>3</option>
          </select>
        </label>
        {select('MaturitySize', 'Adult size', ['Small', 'Medium', 'Large', 'Extra large'])}
        {select('FurLength', 'Fur length', ['Short', 'Medium', 'Long'])}
        {select('Health', 'Health', ['Healthy', 'Minor injury', 'Serious injury'])}
        {select('Vaccinated', 'Vaccinated', medical)}
        {select('Dewormed', 'Dewormed', medical)}
        {select('Sterilized', 'Sterilized', medical)}
        {number('Quantity', 'Number of pets', 100, 1)}
        {number('Fee', 'Fee (RM)', 100000)}
        {number('PhotoAmt', 'Photo count (0–12)', 12)}
        {number('VideoAmt', 'Video count', 99)}
        <label className="col-span-full">
          State · historical long-stay rate
          <select value={rec.State} onChange={(e) => change({ ...rec, State: +e.target.value })}>
            {Object.entries(bundle.state_stats)
              .sort((a, b) => a[1].name.localeCompare(b[1].name))
              .map(([key, s]) => (
                <option key={key} value={key}>
                  {s.name} · {pct(s.long_stay_rate, 2)}
                </option>
              ))}
          </select>
        </label>
        <label className="col-span-full">
          Rescue story
          <textarea
            rows={3}
            value={rec.Description ?? ''}
            onChange={(e) => change({ ...rec, Description: e.target.value })}
          />
        </label>
      </div>
    </section>
  )
}
function Evidence({ bundle }: { bundle: Model1Bundle }) {
  const rates = bundle.counterfactual_uplifts.age_stratified_medical_rates
  return (
    <details className="card mt-6">
      <summary>Observational confounding & Simpson’s paradox</summary>
      <div className="stack mt-5">
        <p>
          Age affects both treatment status and shelter stay. Pooling age groups can hide or even reverse
          an association. Compare the long-stay rates within each age band below.
        </p>
        <div className="tables">
          {Object.entries(rates).map(([label, groups]) => (
            <table key={label}>
              <caption>{label}</caption>
              <thead>
                <tr>
                  <th>Age</th>
                  <th>Yes</th>
                  <th>No</th>
                  <th>Unsure</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(groups).map(([age, r]) => (
                  <tr key={age}>
                    <th>{age}</th>
                    <td>{pct(r.yes_rate, 2)}</td>
                    <td>{pct(r.no_rate, 2)}</td>
                    <td>{pct(r.unsure_rate, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ))}
        </div>
        <p>
          Sterilized pets show higher long-stay rates in all four bands. Reverse causality is plausible
          because a longer stay gives a shelter more time to arrange surgery. We fund spay/neuter as a
          vet-mandated welfare milestone and make no claim that it speeds up adoption.
        </p>
      </div>
    </details>
  )
}
export function Care({ bundle, initial }: { bundle: Model1Bundle; initial: Pet }) {
  const [pet, setPet] = useState(initial),
    [rec, setRec] = useState(pet.profile)
  const [toggles, setToggles] = useState<CounterfactualToggles>(defaults)
  const [selected, setSelected] = useState<string[]>([])
  const sim = simulateCounterfactuals(rec, toggles, bundle),
    p = sim.base
  const total = p.careMilestones.reduce((sum, m) => sum + (selected.includes(m.name) ? m.costRm : 0), 0)
  const metrics = bundle.validation_metrics.champion_lgbm_browser
  return (
    <>
      <div className="presets choices mb-6" data-reveal>
        {pets.map((s) => (
          <button
            key={s.name}
            aria-pressed={pet === s}
            onClick={() => {
              setPet(s)
              setRec(s.profile)
              setToggles(defaults)
              setSelected([])
            }}
          >
            <img alt="" src={s.image} />
            <span>
              <b>{s.name}</b>
              {s.detail}
            </span>
          </button>
        ))}
      </div>
      {!pets.includes(pet) && (
        <div className="tips green mb-5">
          Shelter twin · {pet.name} · {pet.detail}
        </div>
      )}
      <div className="columns" data-reveal>
        <div className="stack">
          <Profile
            bundle={bundle}
            rec={rec}
            change={(next) => {
              setRec(next)
              setSelected([])
            }}
          />
        </div>
        <div className="stack">
          <section className="card stack">
            <SectionTitle
              icon={HeartPulse}
              tag={
                <span
                  className={
                    'tag ' +
                    (p.longStayProb >= 0.48 ? 'rust' : p.longStayProb >= 0.3 ? 'amber' : 'green')
                  }
                >
                  {p.urgencyTier}
                </span>
              }
            >
              Long-stay urgency
            </SectionTitle>
            <div className="row">
              <div className="big">
                <Num value={p.longStayProb * 100} />%
              </div>
              <span>Probability of staying ≥ 100 days</span>
            </div>
            <Meter value={p.longStayProb * 100} tone="rust" />
            <small>
              Model 1 · 5-fold GroupKFold AUC {metrics.roc_auc.toFixed(3)} · Platt ECE{' '}
              {metrics.ece_calibrated.toFixed(4)}
            </small>
            <div className="stats three">
              <Stat label="Expected stay" value={p.expectedStayDays} suffix=" d" />
              <Stat label="Monthly food & litter" prefix="RM " value={p.monthlyFoodRm} digits={0} />
              <Stat
                label="Full-stay food gap"
                prefix="RM "
                value={p.expectedTotalStayFoodRm}
                digits={2}
              />
            </div>
          </section>
          <section className="card stack">
            <SectionTitle
              icon={BookHeart}
              tag={
                <b className="mono text-cinnamon">
                  RM <Num value={p.totalCareGapRm} digits={0} />
                </b>
              }
            >
              Care milestones
            </SectionTitle>
            <div>
              {p.careMilestones.map((m) => (
                <label className="check" key={m.name}>
                  <input
                    type="checkbox"
                    checked={selected.includes(m.name)}
                    onChange={(e) =>
                      setSelected(
                        e.target.checked ? [...selected, m.name] : selected.filter((n) => n !== m.name),
                      )
                    }
                  />
                  {m.name}
                  <code>RM {m.costRm}</code>
                </label>
              ))}
            </div>
            <div className="receipt">
              <div className="row">
                <b>{total ? 'Selected care' : 'All milestones'}</b>
                <code>{rm(total || p.totalCareGapRm)}</code>
              </div>
              <Split amount={total || p.totalCareGapRm} />
            </div>
            <small>
              Per-pet estimates use a 30-day month. Kibble contributes to the food budget, so the two
              totals are shown separately.
            </small>
          </section>
        </div>
      </div>
      <section className="card mt-6 stack" data-reveal>
        <SectionTitle
          icon={FlaskConical}
          tag={<span className="tag amber">Observational estimates</span>}
        >
          What-if care simulator
        </SectionTitle>
        <div className="columns">
          <div>
            {(Object.keys(interventions) as (keyof CounterfactualToggles)[]).map((k) => (
              <label key={k} className="check">
                <input
                  type="checkbox"
                  checked={toggles[k]}
                  onChange={(e) => setToggles({ ...toggles, [k]: e.target.checked })}
                />
                {interventions[k][0]}
                <code>RM {interventions[k][1]}</code>
              </label>
            ))}
            <small>
              Verification assumes uncertain records are confirmed. Completed medical steps cost RM 0.
              Story edits are volunteered.
            </small>
          </div>
          <div className="stats">
            <div className="stat">
              <small>Long-stay probability</small>
              <strong>
                {pct(p.longStayProb)} → {pct(sim.counterfactual.longStayProb)}
              </strong>
              <code>{signed(sim.deltaProbPp)} pp</code>
            </div>
            <Stat label="Expected shelter days saved" value={sim.daysSaved} />
            <Stat
              label="Total intervention cost"
              value={sim.interventionCostRm}
              prefix="RM "
              digits={0}
            />
            <div className="stat">
              <small>RM per shelter-day saved</small>
              <strong>{sim.rmPerDaySaved === null ? '—' : rm(sim.rmPerDaySaved)}</strong>
            </div>
          </div>
        </div>
        <p>
          Expected stay changes from {p.expectedStayDays.toFixed(1)} to{' '}
          {sim.counterfactual.expectedStayDays.toFixed(1)} days ({signed(sim.deltaDays)} days). These
          predictions describe associations and cannot establish a treatment effect.
        </p>
      </section>
      <Evidence bundle={bundle} />
    </>
  )
}
