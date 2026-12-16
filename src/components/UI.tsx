import { useLayoutEffect, useRef, type ReactNode } from 'react'
import { gsap } from 'gsap'
import { Check, ReceiptText, type LucideIcon } from 'lucide-react'

const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches
export function useReveal(key: number) {
  const ref = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    if (reduced() || !ref.current) return
    const ctx = gsap.context(() => {
      gsap.fromTo(
        ':scope > [data-reveal], :scope > div:not([hidden]) [data-reveal]',
        { y: 9, opacity: 0.55 },
        {
          y: 0,
          opacity: 1,
          ease: 'power2.out',
          stagger: 0.055,
          duration: 0.38,
          clearProps: 'transform,opacity',
        },
      )
    }, ref)
    return () => ctx.revert()
  }, [key])
  return ref
}
export function Num({ value, digits = 1 }: { value: number; digits?: number }) {
  const ref = useRef<HTMLSpanElement>(null)
  const prev = useRef(0)
  useLayoutEffect(() => {
    const el = ref.current!
    const fmt = new Intl.NumberFormat('en-US', {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    })
    if (reduced()) {
      el.textContent = fmt.format(value)
      prev.current = value
      return
    }
    const progress = { n: prev.current }
    const tween = gsap.to(progress, {
      n: value,
      duration: 0.4,
      ease: 'power2.out',
      onUpdate: () => {
        prev.current = progress.n
        el.textContent = fmt.format(progress.n)
      },
    })
    return () => {
      tween.kill()
    }
  }, [value, digits])
  return (
    <span className="mono" ref={ref}>
      {value.toFixed(digits)}
    </span>
  )
}
export function Brand() {
  return (
    <div className="brand">
      <svg width="43" height="46" viewBox="0 0 43 46" fill="none" aria-hidden="true">
        <path d="M7 1H35Q41 1 41 8V40Q41 44 36 44H8Q1 44 1 37V9Q1 1 7 1" fill="#b84a27" />
        <path d="M40 36H9C3 36 3 42 9 42H38" fill="#faf6ee" />
        <path d="M30 38V46L33 43L36 46V38" fill="#1d5c43" />
        <g fill="#fff8ec">
          <ellipse cx="10.5" cy="17" rx="3" ry="4.2" transform="rotate(-24 10 17)" />
          <ellipse cx="17.5" cy="11" rx="3.25" ry="4.6" transform="rotate(-10 17 11)" />
          <ellipse cx="26" cy="11" rx="3.25" ry="4.6" transform="rotate(10 26 11)" />
          <ellipse cx="33" cy="17" rx="3" ry="4.2" transform="rotate(24 33 17)" />
          <path d="M12 26C13 23 17 17 22 17C26 17 32 25 31 28C30 33 24 30 22 30C19 30 15 33 12 29Z" />
        </g>
      </svg>
      <div>
        <strong>
          FurFund <em>Edge</em>
        </strong>
        <small>PetFinder.my · AI Fur Good</small>
      </div>
    </div>
  )
}
export const rm = (n: number) =>
  'RM ' + n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
export const pct = (n: number, digits = 1) => (100 * n).toFixed(digits) + '%'
export const signed = (n: number) => (n > 0 ? '+' : '') + n.toFixed(1)
export function SectionTitle({
  icon: Icon,
  children,
  tag,
}: {
  icon: LucideIcon
  children: ReactNode
  tag?: ReactNode
}) {
  return (
    <div className="sectionTitle">
      <h2>
        <Icon />
        {children}
      </h2>
      {tag}
    </div>
  )
}
export function Meter({ value, tone = 'green' }: { value: number; tone?: string }) {
  return (
    <div className={'meter ' + tone}>
      <i style={{ width: Math.max(0, Math.min(value, 100)) + '%' }} />
    </div>
  )
}
export function Stat({
  label,
  value,
  prefix = '',
  suffix = '',
  digits = 1,
}: {
  label: string
  value: number
  prefix?: string
  suffix?: string
  digits?: number
}) {
  return (
    <div className="stat">
      <small>{label}</small>
      <strong>
        {prefix}
        <Num value={value} digits={digits} />
        {suffix}
      </strong>
    </div>
  )
}
export function Split({ amount }: { amount: number }) {
  const care = Math.round(amount * 85) / 100
  return (
    <div className="split">
      <div>
        <span>85% Direct shelter care</span>
        <b>{rm(care)}</b>
      </div>
      <div>
        <span>15% PetFinder.my operations</span>
        <b>{rm(amount - care)}</b>
      </div>
    </div>
  )
}
export const makeId = () =>
  'FF-' + crypto.getRandomValues(new Uint32Array(1))[0].toString(16).toUpperCase().padStart(8, '0')
export function Receipt({ amount, id }: { amount: number; id: string }) {
  return (
    <div role="status" className="receipt">
      <div className="row">
        <strong className="flex items-center gap-2">
          <ReceiptText size={17} />
          Simulated receipt
        </strong>
        <code>{id}</code>
      </div>
      <Split amount={amount} />
      <div className="row">
        <span>AI inference cost</span>
        <code>$0.00</code>
      </div>
    </div>
  )
}
export function Fix({ children }: { children: ReactNode }) {
  return (
    <span className="fix">
      <Check size={14} />
      {children}
    </span>
  )
}
