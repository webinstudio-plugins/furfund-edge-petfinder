import { clamp } from './gbdt'
import { extractRgb128FromSource, extractVision42FromRgb128 } from './model2Vision'

type Options = { cropZoom?: number; warmth?: number; exposureBoost?: number; clarity?: number }
function square(size: number) {
  const c = document.createElement('canvas')
  c.width = c.height = size
  return c
}
export function enhancePortraitCanvas(img: HTMLImageElement, options: Options = {}) {
  const w = img.naturalWidth,
    h = img.naturalHeight
  const f = extractVision42FromRgb128(extractRgb128FromSource(img, w, h), w, h)
  const dim = f[8] < 0.4 || f[0] < 0.42
  const zoom = clamp(options.cropZoom ?? (dim ? 1.5 : 1.12), 1, 3)
  const exposure = clamp(options.exposureBoost ?? clamp((0.57 - f[8]) * 1.8, 0.035, 0.52), -0.5, 0.6)
  const warmth = clamp(options.warmth ?? clamp(14 - 55 * f[29], 3, 16), -30, 30)
  const contrast = clamp(0.64 - f[5], 0.035, 0.14)
  const clarity = clamp(options.clarity ?? (f[12] < 0.05 ? 0.72 : 0.48), 0, 1.5)
  const n = Math.min(1080, Math.max(256, Math.round(Math.min(w, h) / zoom))),
    enhancedCanvas = square(n),
    ctx = enhancedCanvas.getContext('2d')!
  const side = Math.min(w, h) / zoom
  ctx.imageSmoothingQuality = 'high'
  ctx.fillStyle = '#FAF6EE'
  ctx.fillRect(0, 0, n, n)
  ctx.drawImage(img, (w - side) / 2, (h - side) / 2, side, side, 0, 0, n, n)
  const pixels = ctx.getImageData(0, 0, n, n),
    dst = pixels.data
  // A tone curve lifts shadows while keeping white and black endpoints stable.
  const curve = Array.from({ length: 256 }, (_, i) => {
    const v = (i / 255) ** (1 - exposure)
    return 255 * (v + contrast * (v - 0.45) * 4 * v * (1 - v))
  })
  for (let i = 0; i < dst.length; i += 4) {
    const mid = 1 - Math.abs(curve[dst[i + 1]] / 127.5 - 1)
    dst[i] = curve[dst[i]] + mid * warmth
    dst[i + 1] = curve[dst[i + 1]] + mid * warmth * 0.23
    dst[i + 2] = curve[dst[i + 2]] - mid * warmth * 0.56
  }
  const src = dst.slice(),
    stride = n * 4
  for (let y = 1; y < n - 1; y++)
    for (let x = 1; x < n - 1; x++) {
      for (let c = 0; c < 3; c++) {
        const i = y * stride + x * 4 + c
        const blur =
          (4 * src[i] +
            2 * (src[i - 4] + src[i + 4] + src[i - stride] + src[i + stride]) +
            src[i - stride - 4] +
            src[i - stride + 4] +
            src[i + stride - 4] +
            src[i + stride + 4]) /
          16
        dst[i] = src[i] + clarity * (src[i] - blur)
      }
    }
  ctx.putImageData(pixels, 0, 0)
  const appliedFixes = [
    'Square crop',
    exposure >= 0 ? 'Shadow lift' : 'Exposure cut',
    warmth >= 0 ? 'Golden warmth' : 'Cool tones',
    'Clarity',
  ]
  return {
    enhancedCanvas,
    rgb128: extractRgb128FromSource(enhancedCanvas, n, n),
    width: n,
    height: n,
    appliedFixes,
  }
}

export type CardMeta = {
  petName: string
  pawpularityAfter: number
  pawpularityBefore: number
  percentile: number
  shelterTwinTitle: string
  shelterNeed: string
  stateLabel: string
}
export function renderDownloadableCareCard(enhancedCanvas: HTMLCanvasElement, m: CardMeta) {
  const canvas = square(1080),
    ctx = canvas.getContext('2d')!
  const ink = '#1F1A17',
    cream = '#FAF6EE',
    green = '#1D5C43',
    rust = '#B84A27'
  function label(
    t: string,
    x: number,
    y: number,
    size: number,
    color = ink,
    width = 940,
    family = '"Plus Jakarta Sans","Plus Jakarta Sans Variable",sans-serif',
  ) {
    ctx.fillStyle = color
    ctx.font = '600 ' + size + 'px ' + family
    ctx.fillText(t, x, y, width)
  }
  function box(x: number, y: number, w: number, h: number, r: number, fill: string) {
    ctx.beginPath()
    ctx.roundRect(x, y, w, h, r)
    ctx.fillStyle = fill
    ctx.fill()
  }
  box(0, 0, 1080, 1080, 0, cream)
  ctx.strokeStyle = '#D5C6AE'
  ctx.lineWidth = 2
  ctx.strokeRect(22, 22, 1036, 1036)
  label('✦   F U R F U N D    /    C A R E   C A R D', 60, 88, 24, rust)
  ctx.textAlign = 'right'
  label(m.stateLabel, 1020, 88, 26, green, 420)
  ctx.textAlign = 'left'
  ctx.save()
  ctx.beginPath()
  ctx.roundRect(60, 130, 960, 634, 32)
  ctx.clip()
  ctx.drawImage(enhancedCanvas, 60, 0, 960, 960)
  const gradient = ctx.createLinearGradient(0, 510, 0, 764)
  gradient.addColorStop(0, 'transparent')
  gradient.addColorStop(1, 'rgba(24,14,6,.85)')
  ctx.fillStyle = gradient
  ctx.fillRect(60, 510, 960, 254)
  label(m.petName, 98, 710, 98, cream, 858, 'Fraunces,"Fraunces Variable",Georgia,serif')
  ctx.restore()
  box(90, 160, 335, 62, 31, green)
  label('Pawpularity   ' + m.pawpularityAfter.toFixed(2) + ' / 100', 116, 200, 25, cream, 283)
  label('SHELTER TWIN    /    ' + m.shelterTwinTitle, 60, 824, 26, rust)
  label(m.shelterNeed, 60, 887, 36, ink, 956, 'Fraunces,"Fraunces Variable",Georgia,serif')
  label(
    'Portrait score   ' +
      m.pawpularityBefore.toFixed(2) +
      ' → ' +
      m.pawpularityAfter.toFixed(2) +
      '     ·     Percentile   ' +
      m.percentile.toFixed(1),
    60,
    939,
    24,
  )
  box(60, 968, 960, 2, 0, '#D5C6AE')
  label('85% Direct Shelter Care · PetFinder.my FurFund Edge', 60, 1019, 28, green)
  return canvas
}
