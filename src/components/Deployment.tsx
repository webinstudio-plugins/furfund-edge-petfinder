import { useEffect, useRef, useState } from 'react'
import {
  ArrowUpRight,
  ChartColumn,
  CodeXml,
  Copy,
  Database,
  Expand,
  FileChartColumn,
  X,
} from 'lucide-react'
import type { SummaryMetrics } from '../ml/types'
import { SectionTitle, Stat, Split, Meter } from './UI'

const snippet =
  '<iframe src="https://furfund-edge.pages.dev/?embed=1" width="100%" height="520" style="border:0;border-radius:16px;" loading="lazy"></iframe>'
const params = {
  conservative: { title: 'Conservative', paw: 2.8, care: 1.8, sponsor: 0.45 },
  base: { title: 'Base Case', paw: 5.5, care: 3.6, sponsor: 0.85 },
  optimistic: { title: 'Optimistic', paw: 9.5, care: 6.2, sponsor: 1.35 },
}
type Key = keyof typeof params
type Economics = SummaryMetrics['unit_economics']
function Lab({ data }: { data: Economics }) {
  const [key, setKey] = useState<Key>('base')
  const [inputs, setInputs] = useState({ ...params.base, mau: 1000 })
  const s = data.scenarios[key],
    baseline = params[key]
  const { mau, paw, care, sponsor } = inputs
  // Scale the three exported fee-adjusted means independently, preserving the published total at each preset.
  const mean =
    s.total_net_rm_mean +
    (paw / baseline.paw - 1) * s.loop1_pawstudio_net_rm_mean +
    (care / baseline.care - 1) * s.loop2_caregap_net_rm_mean +
    (sponsor / baseline.sponsor - 1) * s.loop3_sponsor_match_net_rm_mean
  const net = Math.max(0, (mean * mau) / 1000)
  const infra = data.infra_cost_usd_per_1k_mau
  const costs: [string, number][] = [
    ['FurFund Edge Static Pages', infra.furfund_edge_static_pages],
    ['Optional Cloudflare Workers KV', infra.furfund_edge_optional_cf_workers_kv_logging],
    ['Typical Cloud GPU + LLM charity app', infra.typical_cloud_gpu_llm_charity_app],
  ]
  function slider(
    k: 'mau' | 'paw' | 'care' | 'sponsor',
    label: string,
    min: number,
    max: number,
    step: number,
    suffix = '',
  ) {
    return (
      <label>
        <span className="row">
          {label}
          <code>
            {inputs[k].toLocaleString('en-US')}
            {suffix}
          </code>
        </span>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={inputs[k]}
          onChange={(e) => setInputs({ ...inputs, [k]: +e.target.value })}
        />
      </label>
    )
  }
  return (
    <section className="card stack mt-6" data-reveal>
      <SectionTitle
        icon={ChartColumn}
        tag={<span className="tag green">10,000 trials per scenario</span>}
      >
        Monte Carlo fundraising lab
      </SectionTitle>
      <div className="choices">
        {(Object.keys(params) as Key[]).map((k) => (
          <button
            key={k}
            aria-pressed={key === k}
            onClick={() => {
              setKey(k)
              setInputs({ ...params[k], mau: 1000 })
            }}
          >
            {params[k].title}
            <strong>RM {Math.round(data.scenarios[k].total_net_rm_mean).toLocaleString('en-US')}</strong>
          </button>
        ))}
      </div>
      <div className="columns">
        <div className="stack">
          <h3>Monthly assumptions</h3>
          {slider('mau', 'Monthly active users', 100, 100000, 100)}
          {slider('paw', 'PawStudio conversion', 0, 25, 0.1, '%')}
          {slider('care', 'Care-gap conversion', 0, 20, 0.1, '%')}
          {slider('sponsor', 'Sponsor actions per user', 0, 3, 0.05)}
          <p>
            Presets use the simulated mean per 1,000 users. Sliders scale each revenue stream after the
            2.5% + RM 1.00 gateway fee per cash transaction. Sponsor actions have no gateway fee.
          </p>
        </div>
        <div className="stack">
          <div className="stats projections">
            <Stat label="Projected net MYR" value={net} digits={2} prefix="RM " />
            <Stat label="Projected net USD" value={net / data.fx_myr_per_usd} digits={2} prefix="$" />
          </div>
          <Split amount={net} />
          <div className="row">
            <h3>Cost per 1K MAU</h3>
            <span className="tag green">0.00% infra burn</span>
          </div>
          {costs.map(([name, cost]) => (
            <div key={name}>
              <div className="row mb-2">
                <span>{name}</span>
                <code>${cost.toFixed(2)}</code>
              </div>
              <Meter value={(100 * cost) / 18.5} tone={cost > 1 ? 'rust' : 'green'} />
            </div>
          ))}
          <small>Static inference cost only · RM {data.fx_myr_per_usd} per USD</small>
        </div>
      </div>
    </section>
  )
}
function Evidence({ data }: { data: SummaryMetrics }) {
  const [index, setIndex] = useState(0)
  const dialog = useRef<HTMLDialogElement>(null)
  const m1 = data.model1.validation_metrics.champion_lgbm_browser,
    m2 = data.model2.validation_metrics,
    m3 = data.model3.validation_metrics.champion_lgbm_browser
  const items = [
    ['Long-stay urgency', '14,993 profiles · AUC ' + m1.roc_auc + ' · Platt ECE ' + m1.ece_calibrated],
    [
      'Pawpularity vision',
      '9,912 photos · RMSE ' +
        m2.stage2b_champion_browser_blend.rmse +
        ' · Decile lift +' +
        m2.top_vs_bottom_decile_lift_pts +
        ' pts',
    ],
    [
      'Sponsor guard',
      '20,000 synthetic sessions · AUC ' +
        m3.roc_auc +
        ' · Recall ' +
        (100 * m3.bot_recall_at_1pct_donor_fpr).toFixed(3) +
        '% at 1% FPR',
    ],
    ['Unit economics', '10,000 trials · Base mean RM 3,243.75 · USD 728.93 per 1K MAU'],
  ]
  const sizes = data.artifact_sizes_kb
  return (
    <section className="card stack mt-6" data-reveal>
      <SectionTitle icon={FileChartColumn}>Validation evidence</SectionTitle>
      <div className="columns gallery">
        {items.map(([title, note], i) => (
          <button
            key={title}
            onClick={() => {
              setIndex(i)
              dialog.current?.showModal()
            }}
          >
            <img loading="lazy" src={'/charts/' + data.charts[i]} alt={title + ' chart'} />
            <span className="row">
              <b>{title}</b>
              <Expand size={16} />
            </span>
            <small>{note}</small>
          </button>
        ))}
      </div>
      <dialog
        ref={dialog}
        aria-label={items[index][0]}
        onClick={(e) => {
          if (e.target === dialog.current) dialog.current.close()
        }}
      >
        <div className="row mb-3">
          <h3>{items[index][0]}</h3>
          <button aria-label="Close chart" className="secondary" onClick={() => dialog.current?.close()}>
            <X size={18} />
          </button>
        </div>
        <a href={'/charts/' + data.charts[index]} target="_blank" rel="noreferrer">
          <img src={'/charts/' + data.charts[index]} alt={items[index][0] + ' · open full resolution'} />
        </a>
      </dialog>
      <div className="footprint stack">
        <SectionTitle icon={Database}>Model footprint & provenance</SectionTitle>
        <div className="mono row">
          <span>Model 1 · {sizes['model1_urgency_gbdt.json'].toFixed(1)} KB</span>
          <span>Model 2 · {sizes['model2_pawpularity_vision.json'].toFixed(1)} KB</span>
          <span>Model 3 · {sizes['model3_antibot_guard.json'].toFixed(1)} KB</span>
          <b>Total · {sizes.total_3_models_kb.toFixed(1)} KB raw / 42.2 KB gz</b>
        </div>
        <div className="flex flex-wrap gap-3">
          <a
            className="secondary"
            href="https://www.kaggle.com/code/webinstudiokr/furfund-edge-ml-pipeline"
            target="_blank"
            rel="noreferrer"
          >
            Public Kaggle Notebook <ArrowUpRight size={16} />
          </a>
          <a
            className="secondary"
            href="https://github.com/webinstudio-plugins/furfund-edge-petfinder"
            target="_blank"
            rel="noreferrer"
          >
            Open-source MIT GitHub repo <ArrowUpRight size={16} />
          </a>
        </div>
      </div>
    </section>
  )
}
function Preview() {
  const frame = useRef<HTMLIFrameElement>(null)
  useEffect(() => {
    const el = frame.current!
    const observer = new ResizeObserver((entries) => {
      const height = entries[0].target.getBoundingClientRect().height
      if (height > 0) el.height = String(Math.ceil(height))
    })
    function observe() {
      observer.disconnect()
      const root = el.contentDocument?.getElementById('root')
      if (root) observer.observe(root)
    }
    el.addEventListener('load', observe)
    observe()
    return () => {
      el.removeEventListener('load', observe)
      observer.disconnect()
    }
  }, [])
  return (
    <iframe
      ref={frame}
      src="/?embed=1"
      title="PetFinder.my listing preview"
      width="100%"
      height="440"
      loading="lazy"
    />
  )
}
export function Deployment({ data }: { data: SummaryMetrics }) {
  const [copy, setCopy] = useState('Copy embed code')
  const box = useRef<HTMLTextAreaElement>(null)
  async function copyCode() {
    try {
      await navigator.clipboard.writeText(snippet)
      setCopy('Copied')
    } catch {
      box.current?.select()
      setCopy('Selected · Copy manually')
    }
  }
  return (
    <>
      <div className="columns preview" data-reveal>
        <Preview />
        <section className="card stack">
          <SectionTitle icon={CodeXml}>PetFinder.my sidebar widget</SectionTitle>
          <p>
            Embed a working care calculator on a pet listing. Model 1 scores the selected profile in the
            browser. Sponsorships are simulated.
          </p>
          <label>
            One-line embed code
            <textarea
              className="snippet"
              rows={4}
              ref={box}
              value={snippet}
              readOnly
              onFocus={(e) => e.target.select()}
            />
          </label>
          <button className="primary" onClick={copyCode}>
            <Copy size={16} />
            {copy}
          </button>
          <a className="secondary" href="/?embed=1" target="_blank" rel="noreferrer">
            Open Standalone ?embed=1 View <ArrowUpRight size={16} />
          </a>
        </section>
      </div>
      <Lab data={data.unit_economics} />
      <Evidence data={data} />
    </>
  )
}
