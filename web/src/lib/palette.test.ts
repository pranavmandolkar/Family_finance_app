import { expect, test } from 'vitest'
import { cycleColors } from './palette'

test('twelve categories get twelve different colours; the 13th is the first to repeat', () => {
  const names = Array.from({ length: 13 }, (_, i) => `Cat ${String(i).padStart(2, '0')}`)
  const c = cycleColors(names)
  expect(new Set(names.slice(0, 12).map((n) => c[n])).size).toBe(12)
  expect(c[names[12]!]).toBe(c[names[0]!])
})

test('the case from real data: Dining and Transportation no longer share a colour', () => {
  const c = cycleColors(['Credit Card', 'Dining', 'Entertainment', 'Food & Dining', 'Healthcare', 'Insurance', 'Other', 'Rent', 'Shopping', 'Transportation', 'Travel', 'Utilities'])
  expect(c.Dining).not.toBe(c.Transportation)
})
