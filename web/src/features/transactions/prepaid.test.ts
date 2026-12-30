import { expect, test } from 'vitest'
import { addMonths, endAfter, partDays, summary, unusedPart } from './prepaid'

test('the end date follows from the number of months, month ends included', () => {
  expect(endAfter('2026-09-17', 6)).toBe('2027-03-16')
  expect(endAfter('2027-01-01', 1)).toBe('2027-01-31')
  expect(addMonths('2027-12-31', 2)).toBe('2028-02-29')
  for (const start of ['2026-09-17', '2026-08-31', '2027-01-31', '2028-02-29']) for (const n of [1, 6, 12, 120]) expect(partDays(start, endAfter(start, n)), `${start} ${n}`).toHaveLength(n)
  expect(partDays('2025-01-31', '2025-04-29')).toEqual(['2025-01-31', '2025-02-28', '2025-03-31']) // as in the API's test
})

test('cancelling after three of six months: half comes back and the monthly cost stays the same', () => {
  const plan = { start: '2026-09-17', end: '2027-03-16', cancelled: null, refund: 0 }
  expect(summary(900, plan, '2026-12-29')).toMatchObject({ months: 6, monthly: 150, counted: 600, status: 'Covered to 2027-03-16' })
  expect(unusedPart(900, plan.start, plan.end, '2026-11-20')).toBe(450)
  expect(summary(900, { ...plan, cancelled: '2026-11-20', refund: 450 }, '2026-12-29')).toMatchObject({ months: 3, monthly: 150, counted: 450 })
  expect(summary(900, { ...plan, start: '2027-01-05', end: '2027-07-04' }, '2026-12-29')).toMatchObject({ counted: 0, status: 'Starts 2027-01-05' })
})
