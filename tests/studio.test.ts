import { readFileSync } from 'node:fs'
import { expect, it } from 'vitest'
import { extractVision42FromRgb128, linearQuantile, predictModel2FromRgb128 } from '../src/ml/model2Vision'
import { portraitCrop, searchPortraitRecipes } from '../src/ml/studioEnhancer'
import type { Model2Bundle } from '../src/ml/types'

const model: Model2Bundle = JSON.parse(readFileSync('public/models/model2_pawpularity_vision.json', 'utf8'))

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
