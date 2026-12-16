import { clamp, dotProduct, evalFlatTrees, sigmoid, standardize } from './gbdt'
import type { Model2Bundle, Target, VisionPrediction } from './types'

const N = 128 * 128
function mean(x: ArrayLike<number>) {
  let sum = 0
  for (let i = 0; i < x.length; i++) sum += x[i]
  return sum / x.length
}
function std(x: ArrayLike<number>, m = mean(x)) {
  let sum = 0
  for (let i = 0; i < x.length; i++) sum += (x[i] - m) ** 2
  return Math.sqrt(sum / x.length)
}
export function linearQuantile(sorted: Float64Array | number[], p: number) {
  const i = p * (sorted.length - 1),
    lo = Math.floor(i),
    frac = i - lo
  return sorted[lo] * (1 - frac) + sorted[Math.min(lo + 1, sorted.length - 1)] * frac
}
// Luminance and gradient are in [0, 1]. Group by range, then sort only the
// buckets containing the interpolation endpoints. Keep every value at float64.
function imageQuantiles(values: Float64Array, fractions: number[]) {
  const offsets = new Uint32Array(258) // bins 0…256 plus an end offset
  for (let i = 0; i < values.length; i++) offsets[Math.floor(values[i] * 256)]++
  for (let i = 1; i < offsets.length; i++) offsets[i] += offsets[i - 1]
  const grouped = new Float64Array(values.length)
  for (let i = 0; i < values.length; i++) {
    const v = values[i]
    grouped[--offsets[Math.floor(v * 256)]] = v
  }
  // Filling backwards turns cumulative counts into starting offsets.
  return fractions.map((p) => {
    const lo = Math.floor(p * (values.length - 1))
    let bucket = 0
    while (offsets[bucket + 1] <= lo) bucket++
    const start = offsets[bucket]
    while (offsets[bucket + 1] <= lo + 1) bucket++
    grouped.subarray(start, offsets[bucket + 1]).sort()
    return linearQuantile(grouped, p)
  })
}
function luminance(rgb: Uint8Array) {
  if (rgb.length !== N * 3) throw new Error('Expected a 128 × 128 RGB image')
  const y = new Float64Array(N)
  for (let i = 0; i < N; i++)
    y[i] = 0.299 * (rgb[3 * i] / 255) + 0.587 * (rgb[3 * i + 1] / 255) + 0.114 * (rgb[3 * i + 2] / 255)
  return y
}
const seam = (diff: number[]) => Math.max(...diff.slice(19, 108)) / (mean(diff) + 1e-4)
const ratio = (a: number, b: number) => (a + 1e-4) / (b + 1e-4)

export function extractVision42FromRgb128(rgb: Uint8Array, origW: number, origH: number): number[] {
  const Y = luminance(rgb)
  const centerSize = 64 * 64,
    borderSize = N - centerSize
  const frame: number[] = []
  const satC = new Float64Array(centerSize)
  const lap = new Float64Array(126 * 126),
    grad = new Float64Array(lap.length),
    lc = new Float64Array(centerSize),
    lb = new Float64Array(lap.length - centerSize)
  let yc = 0,
    yb = 0,
    satB = 0,
    gc = 0,
    gb = 0,
    centerIndex = 0,
    borderIndex = 0
  const rows: number[] = Array(127).fill(0),
    cols: number[] = Array(127).fill(0)
  const quadsY = [0, 0, 0, 0],
    quadsL = [0, 0, 0, 0],
    center = [0, 0, 0],
    border = [0, 0, 0]
  let dark = 0,
    bright = 0,
    high = 0,
    fine = 0,
    asym = 0,
    thirdY = 0,
    thirdL = 0,
    k = 0
  for (let i = 0; i < N; i++) {
    const r = i >> 7,
      c = i & 127,
      y = Y[i]
    const inside = r >= 32 && r < 96 && c >= 32 && c < 96
    const third = r >= 43 && r < 85 && c >= 43 && c < 85
    const q = 2 * Number(r >= 64) + Number(c >= 64) // full-image coordinates, also splits the interior into 63²
    if (y < 0.08) dark++
    if (y > 0.94) bright++
    if (inside) yc += y
    else yb += y
    if (third) thirdY += y
    if (r < 4 || r >= 124 || c < 4 || c >= 124) frame.push(y)
    quadsY[q] += y
    if (c < 64) asym += Math.abs(y - Y[i + 127 - 2 * c])
    if (r < 127) rows[r] += Math.abs(y - Y[i + 128]) / 128
    if (c < 127) cols[c] += Math.abs(y - Y[i + 1]) / 128
    const R = rgb[3 * i] / 255,
      G = rgb[3 * i + 1] / 255,
      B = rgb[3 * i + 2] / 255,
      max = Math.max(R, G, B)
    const sums = inside ? center : border
    sums[0] += R
    sums[1] += G
    sums[2] += B
    const sat = (max - Math.min(R, G, B)) / (max + 1e-6)
    if (inside) satC[centerIndex] = sat
    else satB += sat
    if (!r || !c || r === 127 || c === 127) continue
    const l = Math.abs(4 * y - Y[i - 128] - Y[i + 128] - Y[i - 1] - Y[i + 1])
    const g = 0.25 * (Math.abs(Y[i + 1] - Y[i - 1]) + Math.abs(Y[i + 128] - Y[i - 128]))
    lap[k] = l
    grad[k++] = g
    if (inside) {
      lc[centerIndex++] = l
      gc += g
    } else {
      lb[borderIndex++] = l
      gb += g
    }
    if (third) thirdL += l
    quadsL[q] += l
    if (g > 0.12) high++
    if (l > 0.15) fine++
  }
  const avg = mean(Y),
    lumStd = std(Y, avg),
    lapAvg = mean(lap),
    frameAvg = mean(frame)
  const [lo, median, hi] = imageQuantiles(Y, [0.1, 0.5, 0.9])
  const [red, green, blue] = center.map((v, i) => (v + border[i]) / N)
  const colorDist = Math.hypot(...center.map((v, i) => v / centerSize - border[i] / borderSize))
  const lapCenter = mean(lc),
    lapBorder = mean(lb),
    satCenter = mean(satC)
  const area = 42 * 42
  return [
    avg,
    lumStd,
    lo,
    median,
    hi,
    hi - lo,
    dark / N,
    bright / N,
    yc / centerSize,
    yc / centerSize - yb / borderSize,
    lapAvg,
    std(lap, lapAvg),
    lapCenter,
    std(lc, lapCenter),
    lapBorder,
    std(lb, lapBorder),
    ratio(lapCenter, lapBorder),
    gc / lc.length,
    gb / lb.length,
    imageQuantiles(grad, [0.9])[0],
    high / k,
    seam(rows),
    seam(cols),
    frame.filter((y) => Math.abs(y - frameAvg) < 0.03).length / frame.length,
    fine / k,
    satCenter,
    std(satC, satCenter),
    satB / borderSize,
    satCenter - satB / borderSize,
    red - blue,
    green - 0.5 * (red + blue),
    red,
    green,
    blue,
    colorDist,
    Math.abs(thirdY / area - (avg * N - thirdY) / (N - area)),
    ratio(thirdL / area, (lapAvg * k - thirdL) / (k - area)),
    std(quadsY.map((v) => v / 4096)),
    std(quadsL.map((v) => v / 3969)),
    1 - asym / 8192,
    clamp(origW / Math.max(1, origH), 0.25, 4),
    Math.log1p((origW * origH) / 1e6),
  ]
}

export function extractRgb128FromSource(
  source: HTMLImageElement | HTMLCanvasElement,
  _origW: number,
  _origH: number,
) {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 128
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!
  ctx.imageSmoothingQuality = 'medium'
  ctx.drawImage(source, 0, 0, 128, 128)
  return rgb128FromRgba(ctx.getImageData(0, 0, 128, 128).data)
}

export function rgb128FromRgba(rgba: Uint8ClampedArray) {
  const rgb = new Uint8Array(N * 3)
  for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) rgb[3 * i + c] = rgba[4 * i + c]
  return rgb
}

export function computeSimplePHash(rgb128: Uint8Array) {
  const Y = luminance(rgb128),
    cells: number[] = Array(64).fill(0)
  for (let i = 0; i < N; i++) cells[(i >> 11) * 8 + ((i & 127) >> 4)] += Y[i] / 256
  const avg = mean(cells)
  return cells
    .reduce((hash, x) => (hash << 1n) | BigInt(x >= avg), 0n)
    .toString(16)
    .padStart(16, '0')
}

function coach(f: number[], p: Record<Target, number>) {
  const tips: string[] = []
  if (f[0] < 0.4 || f[6] > 0.08)
    tips.push('Face a window in indirect daylight to bring detail back into the shadows.')
  if (f[7] > 0.1) tips.push('Step into open shade to preserve highlights in the fur.')
  if (p.Blur > 0.12 || f[12] < 0.035)
    tips.push('Tap the nearer eye to focus and steady your elbows before shooting.')
  if (p.Collage > 0.15 || Math.max(f[21], f[22]) > 4)
    tips.push('Use one borderless portrait so seams don’t compete with the face.')
  if (f[5] < 0.36) tips.push('Try a plain background that contrasts with the coat.')
  if (f[16] < 0.9 || p.Near < 0.65 || f[37] > 0.15)
    tips.push('Move closer and place the face near the centre of the frame.')
  if (p.Occlusion > 0.22 || p.Eyes < 0.65)
    tips.push('Shoot at eye level with a clear view of both eyes.')
  if (!tips.length)
    tips.push('Keep this framing and try a second shot with the pet looking toward the lens.')
  return tips
}

export function predictModel2FromRgb128(
  rgb: Uint8Array,
  origW: number,
  origH: number,
  bundle: Model2Bundle,
): VisionPrediction {
  const start = performance.now()
  const features42 = extractVision42FromRgb128(rgb, origW, origH)
  const { scaler_42: s, stage2b_pawpularity: b } = bundle
  const z = standardize(features42, s.mean, s.scale)
  const stage2aProbs = {} as Record<Target, number>
  for (const t of bundle.stage2a_targets) {
    const d = bundle.stage2a_diagnostics[t]
    const lr = sigmoid(dotProduct(z, d.logistic_weights) + d.logistic_bias)
    stage2aProbs[t] =
      d.model_type === 'logistic_l2'
        ? lr
        : d.blend_weight_logistic * lr +
          d.blend_weight_gbdt * sigmoid(evalFlatTrees(d.trees, features42))
  }
  const row = [...features42, ...bundle.stage2a_targets.map((t) => stage2aProbs[t])]
  const pawpularityGbdt = evalFlatTrees(b.trees, row)
  const pawpularityRidge =
    dotProduct(standardize(row, b.scaler_48.mean, b.scaler_48.scale), b.ridge_weights) + b.ridge_bias
  const pawpularity = clamp(
    b.blend_weight_gbdt * pawpularityGbdt + b.blend_weight_ridge * pawpularityRidge,
    b.clip_min,
    b.clip_max,
  )
  const percentile = bundle.empirical_pawpularity_percentiles_0_100[Math.round(pawpularity)]
  const norm = Math.sqrt(dotProduct(z, z)) + 1e-12,
    unit = z.map((v) => v / norm)
  const shelterTwin = bundle.shelter_twin_prototypes
    .map((p) => ({ ...p, cosine: dotProduct(unit, p.unit_centroid_42) }))
    .reduce((a, b) => (a.cosine >= b.cosine ? a : b))
  return {
    features42,
    stage2aProbs,
    pawpularityGbdt,
    pawpularityRidge,
    pawpularity,
    percentile,
    shelterTwin,
    coachingTips: coach(features42, stage2aProbs),
    latencyMs: performance.now() - start,
  }
}
