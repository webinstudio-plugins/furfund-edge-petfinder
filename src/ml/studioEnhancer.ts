import { clamp } from './gbdt'
import { extractRgb128FromSource, predictModel2FromRgb128, rgb128FromRgba } from './model2Vision'
import type { Model2Bundle } from './types'

type Recipe = {
  name: string
  aspect: '1:1' | '4:5'
  scale: number
  centerY: number
  lift: number
  contrast: number
  vibrance: number
  desaturate: number
  bokeh: number
  vignette: number
  warmth: number
  clarity: number
}

const recipes: Recipe[] = [
  {
    name: 'Portrait Bokeh Close-Up', aspect: '1:1', scale: 0.53, centerY: 0.42,
    lift: 0.15, contrast: 0.12, vibrance: 0.14, desaturate: 0.2,
    bokeh: 0.5, vignette: 0.04, warmth: 14, clarity: 0.5,
  },
  {
    name: 'Eye-Level Tight Frame', aspect: '1:1', scale: 0.6, centerY: 0.43,
    lift: 0.13, contrast: 0.21, vibrance: 0.17, desaturate: 0.2,
    bokeh: 0.36, vignette: 0.035, warmth: 13, clarity: 0.68,
  },
  {
    name: 'Low-Light Kennel Rescue', aspect: '1:1', scale: 0.72, centerY: 0.48,
    lift: 0.32, contrast: 0.18, vibrance: 0.12, desaturate: 0.12,
    bokeh: 0.55, vignette: 0.02, warmth: 13, clarity: 0.5,
  },
  {
    name: 'Golden-Hour Studio', aspect: '1:1', scale: 0.96, centerY: 0.5,
    lift: 0.15, contrast: 0.15, vibrance: 0.12, desaturate: 0.18,
    bokeh: 0.4, vignette: 0.035, warmth: 19, clarity: 0.5,
  },
  {
    name: 'Crisp Natural Clarity', aspect: '1:1', scale: 0.84, centerY: 0.48,
    lift: 0.1, contrast: 0.1, vibrance: 0.07, desaturate: 0.06,
    bokeh: 0.25, vignette: 0.02, warmth: 6, clarity: 0.8,
  },
  {
    name: 'Vivid Subject Pop', aspect: '1:1', scale: 0.68, centerY: 0.49,
    lift: 0.18, contrast: 0.13, vibrance: 0.31, desaturate: 0.23,
    bokeh: 0.55, vignette: 0.045, warmth: 16, clarity: 0.55,
  },
  {
    name: 'Soft Editorial 4:5', aspect: '4:5', scale: 0.88, centerY: 0.48,
    lift: 0.21, contrast: 0.08, vibrance: 0.1, desaturate: 0.15,
    bokeh: 0.75, vignette: 0.035, warmth: 12, clarity: 0.4,
  },
  {
    name: 'Gentle Polish', aspect: '1:1', scale: 0.92, centerY: 0.5,
    lift: 0.08, contrast: 0.06, vibrance: 0.06, desaturate: 0.05,
    bokeh: 0.18, vignette: 0.015, warmth: 5, clarity: 0.32,
  },
]

function canvasOfSize(width: number, height: number) {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  return canvas
}

// Use a fraction of the largest inscribed frame, even on landscape uploads.
export function portraitCrop(w: number, h: number, aspect: number, scale: number, centerY: number) {
  const height = Math.min(h, w / aspect) * scale
  const width = height * aspect
  return { x: (w - width) / 2, y: clamp(centerY * h - height / 2, 0, h - height), width, height }
}

function renderPortrait(img: HTMLImageElement, recipe: Recipe, width: number, height: number) {
  // Model 2 stretches even a 4:5 crop to a square. Keep the same source frame at both sizes.
  const aspect = recipe.aspect === '4:5' ? 4 / 5 : 1
  const frame = portraitCrop(
    img.naturalWidth,
    img.naturalHeight,
    aspect,
    recipe.scale,
    recipe.centerY,
  )
  const canvas = canvasOfSize(width, height)
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!
  ctx.imageSmoothingQuality = 'high'
  ctx.fillStyle = '#FAF6EE'
  ctx.fillRect(0, 0, width, height)
  ctx.drawImage(img, frame.x, frame.y, frame.width, frame.height, 0, 0, width, height)
  const src = ctx.getImageData(0, 0, width, height).data
  // A downsampled copy provides soft focus at a consistent radius without transparent edge halos.
  const soft = canvasOfSize(64, 64 / aspect)
  const blur = soft.getContext('2d', { willReadFrequently: true })!
  blur.imageSmoothingQuality = 'medium'
  blur.drawImage(canvas, 0, 0, soft.width, soft.height)
  ctx.drawImage(soft, 0, 0, width, height)
  // Reuse the soft layer as the output buffer. Only the sharp layer needs neighbors.
  const pixels = ctx.getImageData(0, 0, width, height)
  applyPortraitEffects(src, pixels, recipe)
  return { ctx, pixels }
}

function neighborMean(src: Uint8ClampedArray, i: number, dx: number, dy: number) {
  return (src[i - dx] + src[i + dx] + src[i - dy] + src[i + dy]) / 4
}

export function applyPortraitEffects(
  src: Uint8ClampedArray,
  pixels: Pick<ImageData, 'width' | 'height' | 'data'>,
  recipe: Recipe,
) {
  const { width, height, data: dst } = pixels
  // One model pixel along each axis, plus a half-pixel tap for fine fur at export size.
  const dx = 4 * Math.max(1, Math.round(width / 128))
  const dy = 4 * width * Math.max(1, Math.round(height / 128))
  const fineX = 4 * Math.max(1, Math.round(width / 256))
  const fineY = 4 * width * Math.max(1, Math.round(height / 256))
  for (let y = 0; y < height; y++) {
    const v = 2 * (y + 0.5) / height - 1
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4
      const u = 2 * (x + 0.5) / width - 1
      const r2 = u * u + v * v
      // The corners of Model 2's central half-frame are at squared radius 0.5.
      const t = clamp((r2 - 0.5) / 0.55, 0, 1)
      const edge = t * t * (3 - 2 * t)
      const focus = 1 - edge
      const mix = edge * recipe.bokeh
      const r = src[i] + mix * (dst[i] - src[i])
      const g = src[i + 1] + mix * (dst[i + 1] - src[i + 1])
      const b = src[i + 2] + mix * (dst[i + 2] - src[i + 2])
      const lum = 0.299 * r + 0.587 * g + 0.114 * b
      const l = lum / 255
      // Roll off the adjustments before the brightest channel clips.
      const peak = Math.max(r, g, b)
      const headroom = Math.min(1, (255 - peak) / 80)
      const mid = 4 * l * (1 - l) * headroom
      const lift = recipe.lift * (0.18 + 0.82 * focus) * (1 - l)
      const tone = 255 * mid * (lift + recipe.contrast * (l - 0.5)) - lum * recipe.vignette * edge
      const warm = recipe.warmth * mid * (0.15 + focus)
      const chroma = (peak - Math.min(r, g, b)) / 255
      const sat = recipe.vibrance * focus * (1 - chroma) * headroom - recipe.desaturate * edge
      let detail = 0
      if (r2 < 0.5) {
        // Use green as a luminance proxy and apply the same bounded detail to all channels.
        const low = neighborMean(src, i + 1, dx, dy)
        const fine = dx === fineX && dy === fineY ? low : neighborMean(src, i + 1, fineX, fineY)
        const center = (1 - r2 / 0.5) ** 2
        const residual = src[i + 1] - (0.7 * low + 0.3 * fine)
        detail = recipe.clarity * center * headroom * clamp(residual, -14, 14)
      }
      const shift = tone + detail
      dst[i] = r + shift + sat * (r - lum) + warm
      dst[i + 1] = g + shift + sat * (g - lum) + warm * 0.5
      dst[i + 2] = b + shift + sat * (b - lum) - warm * 0.56
    }
  }
}

export function searchPortraitRecipes(bundle: Model2Bundle, previewRgb: (recipe: Recipe) => Uint8Array) {
  const start = performance.now()
  const candidates = recipes.map((recipe) => {
    const portrait = recipe.aspect === '4:5'
    const width = portrait ? 960 : 1080
    const height = portrait ? 1200 : 1080
    // Model 2 uses aspect and megapixels, so describe the planned export.
    const { pawpularity } = predictModel2FromRgb128(previewRgb(recipe), width, height, bundle)
    return { recipe, width, height, pawpularity }
  })
  const winner = candidates.reduce((best, next) =>
    next.pawpularity > best.pawpularity ? next : best,
  )
  return {
    winner,
    searchLatencyMs: performance.now() - start,
    candidateScores: candidates.map(({ recipe, pawpularity }) => ({
      recipeName: recipe.name,
      pawpularity,
    })),
  }
}

export function enhancePortraitCanvas(img: HTMLImageElement, bundle: Model2Bundle) {
  const { winner, candidateScores, searchLatencyMs } = searchPortraitRecipes(bundle, (recipe) =>
    rgb128FromRgba(renderPortrait(img, recipe, 128, 128).pixels.data),
  )
  const { recipe, width, height } = winner
  const { ctx, pixels } = renderPortrait(img, recipe, width, height)
  ctx.putImageData(pixels, 0, 0)
  const enhancedCanvas = ctx.canvas
  return {
    recipeName: recipe.name,
    candidatesEvaluated: candidateScores.length,
    candidateScores,
    searchLatencyMs,
    enhancedCanvas,
    rgb128: extractRgb128FromSource(enhancedCanvas, width, height),
    width,
    height,
    appliedFixes: [
      recipe.aspect === '4:5' ? '4:5 portrait' : 'Square crop',
      'Shadow lift',
      'Warm balance',
      'Center clarity',
      recipe.bokeh >= 0.5 ? 'Soft bokeh' : 'Soft edges',
    ],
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
  const canvas = canvasOfSize(1080, 1080),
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
  const crop = portraitCrop(enhancedCanvas.width, enhancedCanvas.height, 960 / 634, 1, 0.5)
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(enhancedCanvas, crop.x, crop.y, crop.width, crop.height, 60, 130, 960, 634)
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
