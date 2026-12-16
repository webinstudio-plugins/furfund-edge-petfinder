import { useEffect, useMemo } from 'react'

function tracker() {
  const start = performance.now()
  let lastX = 0,
    lastY = 0,
    depth = 0,
    reuse = 0,
    shares = 0,
    pow: number | undefined,
    variance: number | undefined
  const directions: number[] = Array(16).fill(0),
    clicks: number[] = []
  const photos = new Map<string, number>()
  function pointer(e: PointerEvent) {
    const dx = e.clientX - lastX,
      dy = e.clientY - lastY
    if (dx * dx + dy * dy < 9) return
    directions[Math.floor(((Math.atan2(dy, dx) + Math.PI) * 8) / Math.PI) % 16]++
    lastX = e.clientX
    lastY = e.clientY
  }
  function scroll() {
    depth = Math.max(
      depth,
      Math.min(1, scrollY / Math.max(1, document.documentElement.scrollHeight - innerHeight)),
    )
  }
  function click() {
    clicks.push(performance.now())
    if (clicks.length > 512) clicks.shift()
  }
  function photo(hash: string, lumStd: number) {
    reuse = photos.get(hash) ?? 0
    photos.set(hash, reuse + 1)
    // Variance of luminance normalized by the maximum variance in [0, 1].
    variance = 4 * lumStd ** 2
  }
  async function solve() {
    if (!crypto.subtle) throw new Error('Open on HTTPS or localhost to run the browser proof.')
    const stamp = performance.now()
    const nonce = crypto.getRandomValues(new Uint32Array(5))
    for (let i = 0; i < 30000; i++) {
      nonce[4] = i
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', nonce))
      if (digest[0] === 0 && digest[1] < 128) {
        pow = performance.now() - stamp
        return
      }
    }
    throw new Error('Proof expired. Please retry.')
  }
  function snapshot() {
    const now = performance.now(),
      dwell = (now - start) / 1000
    const moves = directions.reduce((a, b) => a + b, 0)
    const entropy = directions.reduce((a, n) => (n ? a - (n / moves) * Math.log2(n / moves) : a), 0)
    const recent = clicks.filter((t) => now - t < 60000)
    const gaps = recent.slice(1).map((t, i) => t - recent[i])
    const mean = gaps.reduce((a, b) => a + b, 0) / gaps.length
    const cv =
      gaps.length >= 2 && mean
        ? Math.sqrt(gaps.reduce((a, t) => a + (t - mean) ** 2, 0) / gaps.length) / mean
        : undefined
    const burst = recent.filter((t) => now - t < 3000).length
    const night = new Date().getHours() < 6 ? (burst - 2.4) / Math.sqrt(2.4) : 0
    const measured = [
      dwell,
      moves ? entropy : undefined,
      cv,
      depth,
      reuse,
      recent.length,
      variance,
      pow,
      Number(innerWidth < 260 || innerHeight < 240),
      burst,
      shares / Math.max(2, dwell),
      night,
    ]
    const baseline = [0, 2.75, 0.5, 0, 0, 0, 0.38, 80, 0, 0, 0, 0]
    return { measured, features: measured.map((value, i) => value ?? baseline[i]) }
  }
  return {
    photo,
    solve,
    snapshot,
    share: () => {
      shares++
    },
    attach() {
      window.addEventListener('pointermove', pointer, { passive: true })
      window.addEventListener('scroll', scroll, { passive: true })
      window.addEventListener('click', click, true)
      return () => {
        window.removeEventListener('pointermove', pointer)
        window.removeEventListener('scroll', scroll)
        window.removeEventListener('click', click, true)
      }
    },
  }
}
export type Telemetry = ReturnType<typeof tracker>
export function useSessionTelemetry() {
  const session = useMemo(tracker, [])
  useEffect(session.attach, [session])
  return session
}
