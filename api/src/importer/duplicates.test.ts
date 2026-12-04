import { expect, test } from 'vitest'
import golden from '../../../golden/expected.json'
import { findPairs, type Tx } from './duplicates'
import { parseCsv } from './csv'

const G = golden as unknown as Record<string, any>
let n = 0
const tx = (date: string, description: string, amount: number, bank: string | null = 'B', account: string | null = null): Tx =>
  ({ id: `t${++n}`, date, description, amountCents: Math.round(amount * 100), bank, account })
const show = (pairs: [Tx, Tx][]) => pairs.map(([a, b]) => [a.date, b.date, a.amountCents, b.amountCents])

test('finds the same pairs as the app on the recorded data, in the same order', () => {
  const rows = parseCsv(G.importer_find_possible_duplicates.csv).rows.map((r) =>
    tx(r.Date!, r.Description!, Number(r.Amount), r.Bank, r.Account || null))
  const got = findPairs(rows, 2).map(([a, b]) => [a, b].map((x) => [x.date, x.description, x.amountCents / 100, x.bank, x.account]))
  const want = (G.importer_find_possible_duplicates.ok as Record<string, any>[][]).map((p) => p.map((x) => [x.Date, x.Description, x.Amount, x.Bank, x.Account]))
  expect(got).toEqual(want)
})

test('the window is inclusive and counts calendar days', () => {
  const at = (d2: string) => findPairs([tx('2026-01-10', 'X', 5), tx(d2, 'X', 5)], 2).length
  expect(at('2026-01-12')).toBe(1)
  expect(at('2026-01-13')).toBe(0)
  expect(findPairs([tx('2026-01-10', 'X', 5), tx('2026-01-13', 'X', 5)], 3)).toHaveLength(1)
  expect(findPairs([tx('2026-02-28', 'X', 5), tx('2026-03-01', 'X', 5)], 1)).toHaveLength(1) // across a month end
})

test('a row is paired with the next one only: three in a row give two pairs', () => {
  const rows = [tx('2026-01-01', 'X', 5), tx('2026-01-02', 'X', 5), tx('2026-01-03', 'X', 5)]
  expect(findPairs(rows, 2).map(([a, b]) => [a.date, b.date])).toEqual([['2026-01-01', '2026-01-02'], ['2026-01-02', '2026-01-03']])
})

test('rows are grouped by description and by the size of the amount, sign ignored, to the cent', () => {
  expect(findPairs([tx('2026-01-01', 'X', 5), tx('2026-01-01', 'Y', 5)], 2)).toHaveLength(0) // other description
  expect(findPairs([tx('2026-01-01', 'X', 5), tx('2026-01-01', 'x', 5)], 2)).toHaveLength(0) // case counts
  expect(findPairs([tx('2026-01-01', 'X', 5), tx('2026-01-01', 'X', 5.01)], 2)).toHaveLength(0)
  expect(show(findPairs([tx('2026-01-01', 'X', -5), tx('2026-01-02', 'X', 5)], 2))).toEqual([['2026-01-01', '2026-01-02', -500, 500]]) // wrong sign / refund
  expect(findPairs([tx('2026-01-01', 'X', 5, 'A'), tx('2026-01-01', 'X', 5, 'B')], 2)).toHaveLength(1) // other bank still pairs
})

test('input order does not matter, and same-day rows keep their stored order', () => {
  const a = tx('2026-01-05', 'X', 5, 'first'), b = tx('2026-01-05', 'X', 5, 'second'), c = tx('2026-01-04', 'X', 5, 'old')
  expect(findPairs([a, b, c], 2).map(([p, q]) => [p.bank, q.bank])).toEqual([['old', 'first'], ['first', 'second']])
  expect(findPairs([c, b, a], 2).map(([p, q]) => [p.bank, q.bank])).toEqual([['old', 'second'], ['second', 'first']]) // stored order = input order
})

test('groups come out by description, then amount', () => {
  const rows = [tx('2026-01-01', 'B', 1), tx('2026-01-01', 'B', 1), tx('2026-01-01', 'A', 9), tx('2026-01-01', 'A', 9), tx('2026-01-01', 'A', 2), tx('2026-01-01', 'A', 2)]
  expect(findPairs(rows, 2).map(([a]) => [a.description, a.amountCents])).toEqual([['A', 200], ['A', 900], ['B', 100]])
})
