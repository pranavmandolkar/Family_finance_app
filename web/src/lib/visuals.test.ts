import { expect, test } from 'vitest'
import { pctChange, signedPct, topShares } from './visuals'

test('percent change is against the earlier value, and absent without a base', () => {
  expect(pctChange(150, 100)).toBe(50)
  expect(pctChange(50, 100)).toBe(-50)
  expect(pctChange(-50, -100)).toBe(50) // a smaller debt is an improvement of the same size
  expect(pctChange(10, 0)).toBeNull()
})

test('the sign is always written', () => {
  expect(signedPct(12.34)).toBe('+12.3%')
  expect(signedPct(-4)).toBe('-4.0%')
  expect(signedPct(0)).toBe('0.0%')
})

test('top shares: largest first, share of everything, zeros and negatives left out, ties by name', () => {
  const t = topShares([['b', 30], ['a', 30], ['c', 40], ['z', 0], ['r', -5]], 2)
  expect(t.map((x) => x.name)).toEqual(['c', 'a'])
  expect(t[0]!.share).toBeCloseTo(40 / 95 * 100) // the total includes the negative, as the screens' totals do
  expect(topShares([], 3)).toEqual([])
  expect(topShares([['a', 0]], 3)).toEqual([])
})
