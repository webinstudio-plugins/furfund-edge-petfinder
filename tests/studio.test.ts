import { readFileSync } from 'node:fs'
import { expect, it } from 'vitest'
import { extractVision42FromRgb128, linearQuantile, predictModel2FromRgb128 } from '../src/ml/model2Vision'
import { applyPortraitEffects, portraitCrop, searchPortraitRecipes } from '../src/ml/studioEnhancer'
import type { Model2Bundle } from '../src/ml/types'

const model: Model2Bundle = JSON.parse(readFileSync('public/models/model2_pawpularity_vision.json', 'utf8'))

const neutral = {
  name: 'Neutral', aspect: '1:1', scale: 1, centerY: 0.5,
  lift: 0, contrast: 0, vibrance: 0, desaturate: 0, bokeh: 0, vignette: 0, warmth: 0, clarity: 0,
} as const

it('keeps the entire Model 2 center sharp while fading into the soft layer at the edges', () => {
  const src = new Uint8ClampedArray(128 * 128 * 4).fill(160)
  const data = new Uint8ClampedArray(src.length).fill(40)
  for (let i = 3; i < src.length; i += 4) src[i] = data[i] = 255
  applyPortraitEffects(src, { width: 128, height: 128, data }, { ...neutral, bokeh: 1 })
  for (let y = 32; y < 96; y++) {
    const start = (128 * y + 32) * 4
    expect(data.subarray(start, start + 64 * 4).every((v, i) => v === src[start + i])).toBe(true)
  }
  expect(data[0]).toBe(40)
  const transition = data[(128 * 64 + 10) * 4]
  expect(transition).toBeGreaterThan(40)
  expect(transition).toBeLessThan(160)
})

it.each([[128, 128, 1, 1], [1080, 1080, 8, 8], [960, 1200, 8, 9]])(
  'preserves detail one model pixel from the center at %d × %d',
  (width, height, rx, ry) => {
    const src = new Uint8ClampedArray(width * height * 4).fill(100)
    const data = src.slice()
    const i = (height / 2 * width + width / 2) * 4
    for (const offset of [-rx, rx, -ry * width, ry * width]) {
      src.fill(90, i + offset * 4, i + offset * 4 + 3)
    }
    applyPortraitEffects(src, { width, height, data }, { ...neutral, clarity: 1 })
    // At 128 the taps coincide. At export the outer tap supplies 70% of the detail.
    const value = width === 128 ? 110 : 107
    expect([...data.slice(i, i + 3)]).toEqual([value, value, value])
  },
)

it('ranks all eight previews by unrounded Model 2 scores at their export dimensions', () => {
  const expected: { recipeName: string; pawpularity: number }[] = []
  const search = searchPortraitRecipes(model, (recipe) => {
    const rgb = new Uint8Array(128 * 128 * 3)
    const portrait = recipe.aspect === '4:5'
    for (let i = 0; i < rgb.length; i++) rgb[i] = (i * (expected.length + 1)) % 251
    const prediction = predictModel2FromRgb128(rgb, portrait ? 960 : 1080, portrait ? 1200 : 1080, model)
    expected.push({ recipeName: recipe.name, pawpularity: prediction.pawpularity })
    return rgb
  })
  expect(expected).toHaveLength(8)
  expect(new Set(expected.map((c) => c.recipeName)).size).toBe(8)
  expect(search.candidateScores).toEqual(expected)
  const best = Math.max(...expected.map((c) => c.pawpularity))
  expect(search.winner.pawpularity).toBe(best)
  expect(search.winner.recipe.name).toBe(expected.find((c) => c.pawpularity === best)?.recipeName)
})

it.each([[1080, 1080], [960, 1200]])('center-covers the card from %d × %d without stretching', (w, h) => {
  const crop = portraitCrop(w, h, 960 / 634, 1, 0.5)
  expect(crop.width).toBeCloseTo(w)
  expect(crop.width / crop.height).toBeCloseTo(960 / 634)
  expect(crop.x + crop.width / 2).toBeCloseTo(w / 2)
  expect(crop.y + crop.height / 2).toBeCloseTo(h / 2)
})

it('keeps upward-biased square and portrait crops inside wide uploads', () => {
  for (const aspect of [1, 4 / 5]) {
    const crop = portraitCrop(1800, 600, aspect, 0.94, 0.43)
    expect(crop.y).toBe(0)
    expect(crop.height).toBeCloseTo(564)
    expect(crop.width).toBeCloseTo(564 * aspect)
    expect(crop.x + crop.width / 2).toBeCloseTo(900)
  }
})

it('matches full sorting when a quantile straddles two distant brightness ranges', () => {
  const rgb = new Uint8Array(128 * 128 * 3)
  const values = new Float64Array(128 * 128)
  for (let i = 0; i < values.length; i++) {
    const v = i % 2 ? 255 - (i % 13) : i % 13
    rgb.fill(v, 3 * i, 3 * i + 3)
    values[i] = v / 255
  }
  const features = extractVision42FromRgb128(rgb, 1080, 1080)
  values.sort()
  for (const [index, p] of [0.1, 0.5, 0.9].entries()) {
    expect(features[2 + index]).toBeCloseTo(linearQuantile(values, p), 12)
  }
})
