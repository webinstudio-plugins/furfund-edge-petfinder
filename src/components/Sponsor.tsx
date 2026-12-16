import { useEffect, useState } from 'react'
import { Activity, FlaskConical, HandHeart, RotateCcw, ShieldCheck, Zap } from 'lucide-react'
import type { Telemetry } from '../hooks/useSessionTelemetry'
import type { Model3Bundle } from '../ml/types'
import { predictModel3, runBotFarmStressTest } from '../ml/model3AntiBot'
import { Meter, SectionTitle, Stat, pct, rm } from './UI'

const burst = [6, 1.05, 0.07, 0.25, 2, 29, 0.12, 30, 1, 19, 1.45, 3.1]
const pretty = (s: string) => s.replaceAll('_', ' ')
const tone = (s: string) => (s === 'ALLOW' ? 'green' : s === 'BLOCK' ? 'rust' : 'amber')

function Stress({ bundle }: { bundle: Model3Bundle }) {
  const [seed, setSeed] = useState(42)
  const [wave, setWave] = useState<ReturnType<typeof runBotFarmStressTest>>()
  return (
    <section className="card stack mt-6" data-reveal>
      <SectionTitle icon={FlaskConical} tag={<span className="tag amber">Synthetic benchmark</span>}>
        Bot-farm stress test
      </SectionTitle>
      <div className="row">
        <p>
          Score 20 organic sessions and 30 simulated abuse cases. Only strict blocks count as catches.
        </p>
        <button
          className="primary"
          data-testid="launch-bot-stress-test"
          onClick={() => {
            setWave(runBotFarmStressTest(bundle, seed))
            setSeed(seed + 1)
          }}
        >
          <Zap size={17} />
          Launch 50-Session Bot-Farm Stress Test
        </button>
      </div>
      {wave && (
        <>
          <div className="stats four" role="status">
            <Stat label="Bot leakage prevented" value={wave.botRecallPct} suffix="%" />
            <Stat label="Sponsor RM protected" value={wave.protectedRm} prefix="RM " digits={2} />
            <Stat label="Organic donor FPR" value={wave.organicFprPct} suffix="%" />
            <Stat label="Batch inference time" value={wave.latencyMs} digits={2} suffix=" ms" />
          </div>
          <div className="columns">
            <div className="stack">
              <h3>Block rates · Wave {seed - 42}</h3>
              {wave.breakdown.map((g) => (
                <div key={g.archetype}>
                  <div className="row mb-2">
                    <span className="capitalize">{pretty(g.archetype)}</span>
                    <code>
                      {g.blocked}/{g.count} · {g.ratePct.toFixed(1)}%
                    </code>
                  </div>
                  <Meter
                    value={g.ratePct}
                    tone={g.archetype === 'organic_pet_lover' ? 'rust' : 'green'}
                  />
                </div>
              ))}
              <small>
                Organic matches unlocked {rm(wave.unlockedRm)}. Stress tests leave the interactive pool
                unchanged.
              </small>
            </div>
            <div className="log" tabIndex={0}>
              <table>
                <caption>Session audit</caption>
                <thead>
                  <tr>
                    <th>Session</th>
                    <th>Risk</th>
                    <th>Decision</th>
                  </tr>
                </thead>
                <tbody>
                  {wave.sessions.map((s, i) => (
                    <tr key={i}>
                      <th>
                        {i + 1} · {pretty(s.archetype)}
                      </th>
                      <td>{pct(s.botProb)}</td>
                      <td>
                        <span className={'tag ' + tone(s.decision)}>{s.decision}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </section>
  )
}

export function Sponsor({
  bundle,
  session,
  active,
}: {
  bundle: Model3Bundle
  session: Telemetry
  active: boolean
}) {
  const [live, setLive] = useState(session.snapshot)
  const [demo, setDemo] = useState(false),
    [working, setWorking] = useState(false)
  const [matches, setMatches] = useState(0),
    [blocked, setBlocked] = useState(0)
  const [note, setNote] = useState(''),
    [challenged, setChallenged] = useState(false)
  useEffect(() => {
    if (!active) return
    const update = () => setLive(session.snapshot())
    update()
    const timer = window.setInterval(update, 700)
    return () => window.clearInterval(timer)
  }, [active, session])
  const prediction = predictModel3(demo ? burst : live.features, bundle)
  const remaining = 2500 - matches * 1.5
  const t = bundle.decision_thresholds
  async function unlock() {
    setWorking(true)
    setNote('')
    try {
      await session.solve()
      const snapshot = session.snapshot()
      setLive(snapshot)
      const result = predictModel3(demo ? burst : snapshot.features, bundle)
      setChallenged(result.decision === 'CHALLENGE')
      if (result.decision === 'ALLOW') {
        setMatches((n) => n + 1)
        setNote('ALLOW · RM 1.50 unlocked for shelter care.')
      } else if (result.decision === 'BLOCK') {
        setBlocked((n) => n + 1)
        setNote('BLOCK · RM 1.50 withheld from this request.')
      } else
        setNote(
          'CHALLENGE · Review the sponsor details, then retry the browser proof. No funds released.',
        )
    } catch (e) {
      setNote(e instanceof Error ? e.message : 'Proof failed. Retry.')
    } finally {
      setWorking(false)
    }
  }
  function simulate() {
    setDemo(!demo)
    setChallenged(false)
    if (!demo && predictModel3(burst, bundle).decision === 'BLOCK') {
      setBlocked((n) => n + 1)
      setNote('BLOCK · Synthetic burst stopped. RM 1.50 protected.')
    } else setNote('')
  }
  return (
    <>
      <section className="card pool stack mb-6" data-reveal>
        <SectionTitle
          icon={HandHeart}
          tag={<span className="tag amber">Simulated Brand Sponsor Pool</span>}
        >
          KibbleCare MY × Selangor VetCare
        </SectionTitle>
        <div className="row">
          <strong className="mono">{rm(remaining)} remaining</strong>
          <span>RM 2,500 Shelter Matching Pool</span>
        </div>
        <Meter value={remaining / 25} />
        <div className="row">
          <span>
            {matches} verified matches · {rm(matches * 1.5)} unlocked
          </span>
          <b>{rm(blocked * 1.5)} protected</b>
        </div>
      </section>
      <div className="columns" data-reveal>
        <section className="card stack">
          <SectionTitle
            icon={Activity}
            tag={
              <span className={'tag ' + (demo ? 'rust' : 'green')}>
                {demo ? 'Simulated burst' : 'Live session'}
              </span>
            }
          >
            Browser telemetry
          </SectionTitle>
          <div className="signals">
            {bundle.features.map((name, i) => {
              const value = demo ? burst[i] : live.measured[i]
              return (
                <div className="row" key={name}>
                  <code>{name}</code>
                  <b className="mono">
                    {value === undefined ? '—' : value.toFixed([4, 5, 8, 9].includes(i) ? 0 : 2)}
                  </b>
                </div>
              )
            })}
          </div>
          <details>
            <summary>How the signals are measured</summary>
            <p className="mt-3">
              Local only. Counts cover the last minute and the last three seconds. The night score
              compares the burst to a Poisson mean of 2.4 before 6 am. Card downloads count as shares.
              Repeated uploads use a 64-bit image hash. Dashes use baseline values until measured
              (entropy 2.75, click CV 0.50, luminance variance 0.38, proof 80 ms).
            </p>
          </details>
        </section>
        <section className="card stack">
          <SectionTitle
            icon={ShieldCheck}
            tag={<span className={'tag ' + tone(prediction.decision)}>{prediction.decision}</span>}
          >
            Sponsor guard
          </SectionTitle>
          <div className="row">
            <strong className="big">{pct(prediction.botProb, 2)}</strong>
            <span>Estimated bot risk</span>
          </div>
          <Meter value={prediction.botProb * 100} tone={tone(prediction.decision)} />
          <small>
            Model 3 · ROC-AUC {bundle.validation_metrics.champion_lgbm_browser.roc_auc.toFixed(4)} on
            20,000 synthetic sessions. Challenge at {t.soft_challenge_threshold.toFixed(4)} · Block at{' '}
            {t.strict_block_1pct_donor_fpr.toFixed(4)} (1% donor FPR).
          </small>
          <p>
            Risk drivers · {prediction.topRiskDrivers.map(pretty).join(', ') || 'No elevated signals'}
          </p>
          <button className="primary" disabled={working || remaining < 1.5} onClick={unlock}>
            {working
              ? 'Running browser proof…'
              : challenged
                ? 'Retry sponsor verification'
                : 'Unlock RM 1.50 Verified Sponsor Match'}
          </button>
          <button className="secondary" disabled={working} onClick={simulate}>
            {demo ? (
              <>
                <RotateCcw size={16} />
                Reset to live session
              </>
            ) : (
              'Simulate Bot Burst Attack'
            )}
          </button>
          {note && (
            <div className="tips" role="status">
              {note}
            </div>
          )}
        </section>
      </div>
      <Stress bundle={bundle} />
    </>
  )
}
