import { expect, test } from 'vitest'
import { matches } from '../transactions/shared'
import { bookedEarlier, during, totals, type TripExpense } from './trips'

const e = (date: string, amount = 10, category: string | null = 'Travel', exact = false): TripExpense => ({ id: date, date, description: 'X', category, sub_category: null, amount, friend: false, trip_id: null, exact, kind: null, full: amount, shared: false, paid_by: null, repaid: 0 })

test('charges that post up to 3 days late are offered, unless the bank said when they happened', () => {
  const on = (d: string, exact = false) => during(e(d, 1, null, exact), '2026-03-30', '2026-04-02')
  expect([on('2026-03-29'), on('2026-03-30'), on('2026-04-05'), on('2026-04-06')]).toEqual([false, true, true, false])
  expect([on('2026-04-02', true), on('2026-04-03', true)]).toEqual([true, false])
})

test('travel booked in the 180 days before is offered, and the search covers categories', () => {
  const early = (d: string, c: string | null = 'Travel') => bookedEarlier(e(d, 1, c), '2026-11-24')
  expect([early('2026-11-10'), early('2026-05-28'), early('2026-05-27'), early('2026-11-24'), early('2026-11-10', 'Dining'), early('2026-11-10', null)]).toEqual([true, true, false, false, false, false])
  const stay = { ...e('2026-11-10'), description: 'AIRBNB * HM1', sub_category: 'Accommodations' }
  expect(['airbnb', 'travel', 'accommodation nov', 'accommodation'].map((q) => matches(q, stay))).toEqual([true, true, false, true])
})

test('totals add up in cents, per group and per day, both ends included', () => {
  const t = totals([e('a', 0.1), e('b', 0.2), e('c', 89.7, 'Dining'), e('d', 10, null)], '2026-03-01', '2026-03-04', (x) => x.category ?? 'None')
  expect(t).toMatchObject({ total: 100, days: 4, perDay: 25 })
  expect(t.groups.map((c) => [c.name, c.amount])).toEqual([['Dining', 89.7], ['None', 10], ['Travel', 0.3]])
  expect(t.groups[0]!.share).toBeCloseTo(89.7) // percent, as RankBars shows it
  expect(totals([], '2026-03-01', '2026-03-01', () => '')).toMatchObject({ total: 0, perDay: 0, groups: [] })
})
