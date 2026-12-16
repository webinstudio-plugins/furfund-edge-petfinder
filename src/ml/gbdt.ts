import type { FlatTree } from './types'
export const clamp = (x: number, min: number, max: number) => Math.max(min, Math.min(max, x))
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-clamp(x, -40, 40)))
export function evalFlatTree({ f, t, l, r, v }: FlatTree, row: number[]) {
  let node = 0
  while (f[node] !== -1) node = row[f[node]] <= t[node] ? l[node] : r[node]
  return v[node]
}
export function evalFlatTrees(trees: FlatTree[], row: number[]) {
  let sum = 0
  for (const tree of trees) sum += evalFlatTree(tree, row)
  return sum
}
export const dotProduct = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * b[i], 0)
export const standardize = (x: number[], mean: number[], scale: number[]) =>
  x.map((v, i) => (v - mean[i]) / scale[i])
