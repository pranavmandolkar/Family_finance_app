import { expect, test } from 'vitest'
import { kindOf } from './kinds'
import type { TripExpense } from './trips'

const e = (description: string, category: string | null = 'Other', sub_category: string | null = 'General', kind: string | null = null): TripExpense =>
  ({ id: description, date: '2026-11-25', description, category, sub_category, amount: 1, friend: false, trip_id: 't', exact: false, kind, full: 1, shared: false, paid_by: null, repaid: 0 })
const auto = (...a: Parameters<typeof e>) => kindOf([])(e(...a))

test('the sub-category decides, then words in the description, then the category', () => {
  expect([auto('X', 'Travel', 'Accommodations'), auto('X', 'Travel', 'Airfare'), auto('X', 'Travel', 'Car'), auto('X', 'Transportation', 'Rideshare'), auto('X', 'Shopping', 'Grocery')]).toEqual(['Accommodation', 'Flights', 'Car rental', 'Local transport', 'Groceries'])
  expect([auto('X', 'Dining'), auto('X', 'Entertainment'), auto('X'), auto('X', null, null)]).toEqual(['Food & drinks', 'Activities', 'Other', 'Other'])
  for (const [d, kind] of [['PHILLIPS 66 - EXIT 12', 'Gas & charging'], ["LOVE'S #0100 OUTSIDE", 'Gas & charging'], ['SPEEDWAY 1234', 'Gas & charging'], ['SQ *TAQUERIA EL SOL', 'Food & drinks'], ['TST* THE CORNER', 'Food & drinks'], ['PARK SNACK BAR', 'Food & drinks'],
    ['UBER *EATS', 'Food & drinks'], ['UBER *TRIP', 'Local transport'], ['CITY AIRPORT PARKING', 'Local transport'], ['SOUTHWES 5262', 'Flights'], ['HOLIDAY INN 12', 'Accommodation'], ['HERTZ #1', 'Car rental'],
    ['ALBERTSONS MRKT 1', 'Groceries'], ['CITY MUSEUM', 'Activities'], ['MOUNTAIN GIFT SHOP', 'Shopping'], ['DINNERWARE BARN', 'Other']] as const) expect(auto(d), d).toBe(kind)
})

test('a pick wins, and serves the same vendor elsewhere', () => {
  const picked = e('HAPPY TRAILS LLC', 'Other', 'General', 'Activities'), k = kindOf([picked])
  expect([k(picked), k(e('HAPPY TRAILS LLC')), k(e('HAPPY TRAILS LLC', 'Other', 'General', 'Shopping')), k(e('SOMETHING ELSE'))]).toEqual(['Activities', 'Activities', 'Shopping', 'Other'])
  expect(kindOf([])(e('X', 'Dining', null, 'No such kind'))).toBe('Food & drinks')
})
