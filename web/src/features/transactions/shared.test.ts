import { expect, test } from 'vitest'
import { matches, open, suggestedShare } from './shared'

test('open amount and suggested share add up in cents, and a share is never negative', () => {
  expect(open(150, [{ amount: '100.10' }, { amount: 49.9 }])).toBe(0)
  expect(open(150, [{ amount: 100 }, { amount: '' }])).toBe(50)
  expect(open(40, [{ amount: 45 }])).toBe(-5)
  expect([suggestedShare(200, []), suggestedShare(200, [{ amount: 149.99 }]), suggestedShare(200, [{ amount: 240 }])]).toEqual(['', '50.01', '0.00'])
})

test('search needs every word, in the text, date or amount', () => {
  const r = { date: '2026-02-10', description: 'GROUP DINNER', amount: 1200 }
  for (const q of ['', 'dinner', 'dinner 2026-02', '$1,200', '1200.00']) expect(matches(q, r)).toBe(true)
  for (const q of ['lunch', 'dinner 2025']) expect(matches(q, r)).toBe(false)
})
