import { useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { predictModel1 } from '../ml/model1Urgency'
import type { Model1Bundle } from '../ml/types'
import { pets } from '../pets'
import { Brand, Meter, Split, pct } from './UI'

export function Widget({ bundle }: { bundle: Model1Bundle }) {
  const [index, setIndex] = useState(0),
    [amount, setAmount] = useState(0)
  const pet = pets[index],
    p = predictModel1(pet.profile, bundle)
  return (
    <main className="card widget max-w-[440px] mx-auto">
      <Brand />
      <div className="widgetPet">
        <img src={pet.image} alt={pet.name} />
        <label>
          Shelter pet
          <select
            value={index}
            onChange={(e) => {
              setIndex(+e.target.value)
              setAmount(0)
            }}
          >
            {pets.map((s, i) => (
              <option value={i} key={i}>
                {s.name}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="row">
        <strong>Long-stay risk ≥ 100 days</strong>
        <code>
          {pct(p.longStayProb)} · {p.urgencyTier}
        </code>
      </div>
      <Meter value={p.longStayProb * 100} tone="rust" />
      <div className="row">
        <span>Monthly food & litter gap</span>
        <b className="mono">RM {p.monthlyFoodRm}</b>
      </div>
      <p>Sponsor a care milestone · Simulated</p>
      <div className="choices">
        {[
          [15, 'Deworming'],
          [25, 'Kibble'],
          [40, 'Vaccine'],
        ].map(([v, name]) => (
          <button key={v} aria-pressed={amount === v} onClick={() => setAmount(Number(v))}>
            <strong>RM {v}</strong>
            {name}
          </button>
        ))}
      </div>
      {amount > 0 && (
        <div role="status" className="receipt">
          <b>Simulated receipt · RM {amount}</b>
          <Split amount={amount} />
        </div>
      )}
      <a href="/" className="external" target="_blank" rel="noopener noreferrer">
        Open Full FurFund Studio <ArrowUpRight size={16} />
      </a>
    </main>
  )
}
