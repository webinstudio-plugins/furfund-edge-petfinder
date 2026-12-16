import { useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  Camera,
  ChartNoAxesColumn,
  Clock3,
  Download,
  HeartHandshake,
  ImagePlus,
  Lightbulb,
  LockKeyhole,
  PawPrint,
  ScanLine,
  Sparkles,
  Upload,
} from 'lucide-react'
import { computeSimplePHash, extractRgb128FromSource, predictModel2FromRgb128 } from '../ml/model2Vision'
import { enhancePortraitCanvas, renderDownloadableCareCard } from '../ml/studioEnhancer'
import type { Model2Bundle, Target, VisionPrediction } from '../ml/types'
import type { Telemetry } from '../hooks/useSessionTelemetry'
import { samples, twinPet, type Pet } from '../pets'
import { Fix, Meter, Num, Receipt, SectionTitle, makeId, pct, signed } from './UI'

async function processPhoto(src: string, bundle: Model2Bundle) {
  const image = new Image()
  image.src = src
  await image.decode()
  const { naturalWidth: w, naturalHeight: h } = image
  const rgb = extractRgb128FromSource(image, w, h)
  const before = predictModel2FromRgb128(rgb, w, h, bundle)
  const edit = enhancePortraitCanvas(image, bundle)
  const after = predictModel2FromRgb128(edit.rgb128, edit.width, edit.height, bundle)
  return {
    before,
    after,
    src,
    edit,
    hash: computeSimplePHash(rgb),
  }
}
type Portrait = Awaited<ReturnType<typeof processPhoto>>

function Gauge({ result, after = false }: { result: VisionPrediction; after?: boolean }) {
  return (
    <div className={'gauge ' + (after ? 'after' : '')}>
      <svg viewBox="0 0 120 72" aria-hidden="true">
        <path
          d="M9 62a51 51 0 0 1 102 0"
          stroke="#eee6d9"
          strokeWidth="9"
          fill="none"
          strokeLinecap="round"
        />
        <path
          d="M9 62a51 51 0 0 1 102 0"
          pathLength="100"
          stroke="currentColor"
          strokeWidth="9"
          fill="none"
          strokeLinecap="round"
          strokeDasharray={result.pawpularity + ' 100'}
        />
      </svg>
      <strong>
        <Num value={result.pawpularity} digits={2} />
      </strong>
      <span>{after ? 'Enhanced' : 'Original'}</span>
    </div>
  )
}
function Scores({ photo: p }: { photo: Portrait }) {
  const delta = p.after.pawpularity - p.before.pawpularity
  return (
    <section className="card scores">
      <SectionTitle
        icon={ChartNoAxesColumn}
        tag={
          <span title="Time to render and score preview recipes" className="time">
            <Clock3 size={13} />
            {p.edit.candidatesEvaluated} recipes · {p.edit.searchLatencyMs.toFixed(0)} ms
          </span>
        }
      >
        Pawpularity
      </SectionTitle>
      <div className="gaugeRow">
        <Gauge result={p.before} />
        <div className="delta">
          <span className={'tag ' + (delta >= 0 ? 'green' : 'rust')}>{signed(delta)} pts</span>
          <ArrowRight size={22} />
        </div>
        <Gauge result={p.after} after />
      </div>
      <div className="recipe">
        ML-selected: {p.edit.recipeName} (best of {p.edit.candidatesEvaluated})
      </div>
      <div className="rank">
        Percentile{' '}
        <b>
          {p.before.percentile.toFixed(1)} → {p.after.percentile.toFixed(1)}
        </b>{' '}
        · 9,912 PetFinder.my photos
      </div>
    </section>
  )
}
function status(t: Target, p: number) {
  if (t === 'Subject Focus') return p >= 0.05 ? 'Good' : p >= 0.015 ? 'Watch' : 'Fix'
  const risk = t === 'Eyes' || t === 'Near' ? 1 - p : p
  return risk < 0.2 ? 'Good' : risk < 0.45 ? 'Watch' : 'Fix'
}
function Diagnostics({ photo: p, bundle }: { photo: Portrait; bundle: Model2Bundle }) {
  const [mode, setMode] = useState(1)
  const enhanced = mode !== 0
  const data = enhanced ? p.after : p.before
  return (
    <section className="card diagnostics">
      <SectionTitle icon={ScanLine} tag={<span className="eyebrow">Stage 2A</span>}>
        Composition audit
      </SectionTitle>
      <div className="switcher">
        {['Original', 'Enhanced', 'Change'].map((v, i) => (
          <button key={v} aria-pressed={mode === i} onClick={() => setMode(i)}>
            {v}
          </button>
        ))}
      </div>
      <div className="auditRow caption">
        <span>Signal</span>
        <span>{mode === 2 ? 'Change (pp)' : 'Probability'}</span>
        <span>{mode === 2 ? 'After' : 'Status'}</span>
        <span title="5-fold out-of-fold AUC">5-fold AUC</span>
      </div>
      {bundle.stage2a_targets.map((t) => {
        const prob = data.stage2aProbs[t],
          grade = status(t, prob)
        const diff = 100 * (p.after.stage2aProbs[t] - p.before.stage2aProbs[t])
        const tone = grade === 'Good' ? 'green' : grade === 'Watch' ? 'amber' : 'rust'
        return (
          <div className="auditRow" key={t}>
            <span>{t}</span>
            <div>
              <Meter tone={tone} value={mode === 2 ? Math.abs(diff) : 100 * prob} />
              <code>{mode === 2 ? signed(diff) : pct(prob)}</code>
            </div>
            <span className={'tag ' + tone}>{grade}</span>
            <code title="Out-of-fold ROC-AUC">
              {bundle.validation_metrics.stage2a_oof_diagnostics[t].roc_auc_exported.toFixed(3)}
            </code>
          </div>
        )
      })}
      <small className="auditNote">
        5-fold out-of-fold AUC measures each signal’s validation performance. Status tags use studio
        guidelines.
      </small>
      <div className="tips">
        <Lightbulb size={18} />
        <div>
          <strong>Studio tips</strong>
          {data.coachingTips.map((t) => (
            <p key={t}>{t}</p>
          ))}
        </div>
      </div>
    </section>
  )
}
function Checkout() {
  const [tier, setTier] = useState(18),
    [ref, setRef] = useState('')
  return (
    <section className="card stack">
      <SectionTitle
        icon={HeartHandshake}
        tag={<span className="tag amber">Simulated Payment Hook</span>}
      >
        PawStudio Pack
      </SectionTitle>
      <p>Pay what you want for the portrait pack. Your simulated purchase supports the shelter twin.</p>
      <div className="choices">
        {[
          [8, 'Supporter'],
          [18, 'Care Hero'],
          [35, 'Shelter Champion'],
        ].map(([amount, title]) => (
          <button
            key={title}
            aria-pressed={tier === amount}
            onClick={() => {
              setTier(Number(amount))
              setRef('')
            }}
          >
            <strong>RM {amount}</strong>
            {title}
            {amount === 18 && <small>Recommended</small>}
          </button>
        ))}
      </div>
      <label>
        Payment method
        <select onChange={() => setRef('')}>
          <option>FPX Online Banking</option>
          <option>ToyyibPay</option>
          <option>Stripe MYR (Sandbox)</option>
        </select>
      </label>
      <button className="primary" onClick={() => setRef(makeId())}>
        Generate Simulated Receipt
      </button>
      {ref && <Receipt amount={tier} id={ref} />}
    </section>
  )
}
export function Studio({
  bundle,
  session,
  openCare,
}: {
  bundle: Model2Bundle
  session: Telemetry
  openCare: (pet: Pet) => void
}) {
  const [photo, setPhoto] = useState<Portrait>(),
    [sample, setSample] = useState<Pet | undefined>(samples[0])
  const [name, setName] = useState('Kopi'),
    [error, setError] = useState(''),
    [busy, setBusy] = useState(false),
    [drag, setDrag] = useState(false)
  const input = useRef<HTMLInputElement>(null),
    sequence = useRef(0),
    currentBlob = useRef('')
  async function load(source: Pet | File) {
    const ticket = ++sequence.current
    const preset = 'profile' in source ? source : undefined
    const src = preset ? preset.image : URL.createObjectURL(source as File)
    setBusy(true)
    setError('')
    try {
      const result = await processPhoto(src, bundle)
      if (ticket !== sequence.current) return
      if (!preset) session.photo(result.hash, result.before.features42[1])
      if (currentBlob.current) URL.revokeObjectURL(currentBlob.current)
      currentBlob.current = preset ? '' : src
      setSample(preset)
      setPhoto(result)
      setName(preset?.name ?? source.name.replace(/\.[^.]*$/, '').slice(0, 28))
    } catch {
      if (ticket === sequence.current)
        setError('Couldn’t read this photo. Try a JPEG, PNG or WebP image.')
    } finally {
      if (!preset && src !== currentBlob.current) URL.revokeObjectURL(src)
      if (ticket === sequence.current) setBusy(false)
    }
  }
  useEffect(() => {
    void load(samples[0])
    return () => {
      sequence.current++
      if (currentBlob.current) URL.revokeObjectURL(currentBlob.current)
    }
  }, [])
  const twin = photo?.after.shelterTwin
  const match = twin && twinPet(twin)
  async function download() {
    if (!photo || !twin) return
    await document.fonts.ready
    const petName = name.trim() || 'Shelter friend'
    const canvas = renderDownloadableCareCard(photo.edit.enhancedCanvas, {
      petName,
      pawpularityBefore: photo.before.pawpularity,
      pawpularityAfter: photo.after.pawpularity,
      percentile: photo.after.percentile,
      shelterTwinTitle: twin.visual_archetype,
      shelterNeed: twin.shelter_twin_profile,
      stateLabel: 'Malaysia',
    })
    canvas.toBlob((blob) => {
      if (!blob) {
        setError('Couldn’t export this card. Please retry.')
        return
      }
      const a = document.createElement('a')
      a.href = URL.createObjectURL(blob)
      a.download = petName + '-FurFund.png'
      a.click()
      session.share()
      setTimeout(() => URL.revokeObjectURL(a.href), 10000)
    }, 'image/png')
  }
  return (
    <>
      <div className="studioGrid">
        <section className="card portrait" data-reveal>
          <SectionTitle
            icon={Camera}
            tag={
              <span className="private">
                <LockKeyhole size={14} />
                Processed on device
              </span>
            }
          >
            Pet portrait
          </SectionTitle>
          <div
            className={'drop ' + (drag ? 'drag' : '')}
            onDragOver={(e) => {
              e.preventDefault()
              setDrag(true)
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDrag(false)
              const f = e.dataTransfer.files[0]
              if (f) void load(f)
            }}
          >
            <input
              type="file"
              accept="image/*"
              ref={input}
              data-testid="photo-upload-input"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) void load(file)
                e.target.value = ''
              }}
            />
            <button className="primary" onClick={() => input.current?.click()}>
              <Upload size={17} />
              Upload photo
            </button>
            <span>or drag & drop an image here</span>
          </div>
          {error && <p role="alert">{error}</p>}
          <div className="samples">
            <span>Try a sample</span>
            {samples.map((s) => (
              <button
                key={s.name}
                aria-label={s === samples[0] ? 'Kopi (Poor Light)' : s.name}
                title={s === samples[0] ? 'Kopi (Poor Light)' : s.detail}
                aria-pressed={sample === s}
                onClick={() => load(s)}
              >
                <img src={s.image} alt="" />
                {s.name}
              </button>
            ))}
          </div>
          {photo ? (
            <>
              <div className="photos" aria-busy={busy}>
                <figure>
                  <img src={photo.src} alt={'Original portrait of ' + name} />
                  <figcaption>Original</figcaption>
                </figure>
                <span className="advance">
                  <ArrowRight size={19} />
                </span>
                <figure>
                  <div
                    role="img"
                    aria-label={'Enhanced portrait of ' + name}
                    ref={(el) => el?.replaceChildren(photo.edit.enhancedCanvas)}
                  />
                  <figcaption>
                    <Sparkles size={14} />
                    PawStudio Enhanced
                  </figcaption>
                </figure>
              </div>
              <div className="fixes">
                {photo.edit.appliedFixes.map((v) => (
                  <Fix key={v}>{v}</Fix>
                ))}
              </div>
              <div className="download">
                <label>
                  Pet name
                  <input maxLength={28} value={name} onChange={(e) => setName(e.target.value)} />
                </label>
                <button className="primary" disabled={busy} onClick={download}>
                  <Download size={18} />
                  Download 1080×1080 Care Card PNG
                </button>
              </div>
            </>
          ) : (
            <div className="skeleton">
              <ImagePlus />
              {busy ? 'Processing portrait…' : 'Choose a portrait'}
            </div>
          )}
        </section>
        <aside className="stack" data-reveal>
          {photo && (
            <>
              <Scores photo={photo} />
              <Diagnostics photo={photo} bundle={bundle} />
            </>
          )}
        </aside>
      </div>
      <div className="pair" data-reveal>
        {twin && match && (
          <section className="card stack twin">
            <SectionTitle icon={PawPrint} tag={<span className="tag green">Cosine match</span>}>
              Shelter twin
            </SectionTitle>
            <div className="twinIntro">
              <img src={match.image} alt="Illustrative sample pet" />
              <div>
                <small>{twin.visual_archetype}</small>
                <h3>{match.name}</h3>
                <p>{match.detail}</p>
              </div>
            </div>
            <div className="stats">
              <div className="stat">
                <small>Similarity</small>
                <strong>{pct(twin.cosine)}</strong>
              </div>
              <div className="stat">
                <small>Cluster share</small>
                <strong>{twin.cluster_share_pct}%</strong>
              </div>
            </div>
            <p>
              The enhanced portrait is closest to this visual cluster among six learned from 9,912
              photos. The twin is an illustrative care profile.
            </p>
            <button className="secondary" onClick={() => openCare(match)}>
              Simulate Twin’s Care Gap <ArrowRight size={17} />
            </button>
          </section>
        )}
        <Checkout key={photo?.src} />
      </div>
    </>
  )
}
