import { expect, test } from 'vitest'
import { allocate, matches, mergeLines, open, shares } from './shared'

test('the open amount adds up in cents', () => {
  expect(open(150, [{ amount: '100.10' }, { amount: 49.9 }])).toBe(0)
  expect(open(150, [{ amount: 100 }, { amount: '' }])).toBe(50)
  expect(open(40, [{ amount: 45 }])).toBe(-5)
})

test('search needs every word, in the text, date or amount', () => {
  const r = { date: '2026-02-10', description: 'GROUP DINNER', amount: 1200 }
  for (const q of ['', 'dinner', 'dinner 2026-02', '$1,200', '1200.00']) expect(matches(q, r)).toBe(true)
  for (const q of ['lunch', 'dinner 2025']) expect(matches(q, r)).toBe(false)
})

const bill = (id: string, amount: number, typed: string | null = null, date = '2026-02-10') => ({ id, date, amount, typed })
test('shares: typed wins, then people, then payments in proportion to each bill', () => {
  const trip = [bill('hotel', 600), bill('dinner', 200)]
  expect(shares(trip, [], 0)).toEqual(['', ''])
  expect(shares(trip, [], 4)).toEqual(['150.00', '50.00'])
  expect(shares(trip, [{ amount: 400 }], 0)).toEqual(['300.00', '100.00'])
  expect(shares([bill('hotel', 600, '150'), bill('dinner', 200)], [{ amount: 600 }], 0)).toEqual(['150', '50.00']) // 450 goes to the hotel, 150 is left
  expect(shares([bill('a', 200)], [{ amount: 240 }], 0)).toEqual(['0.00'])
  const odd = shares([bill('a', 10), bill('b', 10), bill('c', 10)], [{ amount: 10 }], 0).map(Number)
  expect(odd.reduce((t, x) => t + x, 0)).toBeCloseTo(20, 10)
})

test('allocate fills the oldest bill first, keeps every cent, and leaves extra unused', () => {
  const z = { payment_id: 'z', date: '2026-03-01', description: 'Sam', amount: 250 }, cash = { payment_id: null, date: '2026-03-02', description: 'cash', amount: 60 }
  const out = allocate([{ id: 'new', date: '2026-02-12', owed: 150 }, { id: 'old', date: '2026-02-10', owed: 150 }], [z, cash])
  expect(out.get('old')).toEqual([{ ...z, amount: 150 }])
  expect(out.get('new')).toEqual([{ ...z, amount: 100 }, { ...cash, amount: 60 }]) // 50 is owed, the 10 extra in cash stays recorded
  expect(allocate([{ id: 'a', date: '2026-02-10', owed: 100 }], [z]).get('a')).toEqual([{ ...z, amount: 100 }])
})

test('a saved bill brings its payments into the group and takes them out again', () => {
  const line = { payment_id: 'z' as string | null, date: 'd', description: 'Sam', amount: '100' }
  const saved = [{ payment_id: 'z', date: 'd', description: 'Sam', amount: 50 }, { payment_id: null, date: 'd', description: 'cash', amount: 5 }]
  const joined = mergeLines([line], saved, 1)
  expect(joined.map((x) => x.amount)).toEqual(['150', '5'])
  expect(mergeLines(joined, saved, -1)).toEqual([line])
})
