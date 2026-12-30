import { expect, test } from 'vitest'
import { evenShare, groupSums, payers } from './group'
import type { Trip, TripExpense } from './trips'

const e = (x: Partial<TripExpense>): TripExpense => ({ id: 'x', date: '2026-11-25', description: 'X', category: null, sub_category: null, amount: 0, friend: false, trip_id: 't', kind: null, exact: false, full: null, shared: false, paid_by: null, repaid: 0, ...x })
const trip = (...payments: Trip['payments']): Trip => ({ id: 't', name: 'T', start: '2026-11-24', end: '2026-11-30', family: 3, people: 7, payments })
const pay = (amount: number, incoming: boolean) => ({ payment_id: null, date: '2026-12-01', description: 'Sam', amount, incoming })

test('who owes whom: your bills at the others\' part, their bills at yours, less what was paid either way', () => {
  expect([evenShare(1400, 3, 7), evenShare(210, 3, 7), evenShare(100, 1, 3)]).toEqual([600, 90, 33.33])
  const bills = [e({ full: 1400, amount: 600, shared: true }), e({ friend: true, full: 210, amount: 90 }), e({ full: 45, amount: 45 })] // the last is the family's own
  expect(groupSums(trip(), bills)).toEqual({ full: 1610, unknown: 0, balance: 710 })
  expect(groupSums(trip(pay(700, true), pay(5, false)), bills).balance).toBe(15)
  expect(groupSums(trip(), [e({ full: 1400, amount: 600, shared: true, repaid: 800 }), e({ friend: true, amount: 90, repaid: 40 })])).toEqual({ full: 1400, unknown: 1, balance: -50 })
})

test('what each person paid up front, the family\'s own purchases and unknown bills left out', () => {
  const friend = (paid_by: string | null, full: number | null) => e({ friend: true, shared: true, paid_by, full, amount: 1 })
  expect(payers([e({ full: 1400, shared: true }), e({ full: 45 }), friend('Sam', 210), friend('Sam', 40.5), friend(null, 10), friend('Ann', null)])).toEqual([{ name: 'You', total: 1400 }, { name: 'Sam', total: 250.5 }, { name: 'A friend', total: 10 }])
})
