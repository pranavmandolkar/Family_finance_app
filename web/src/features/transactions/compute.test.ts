import { expect, test } from 'vitest'
import golden from '../../../../golden/expected.json'
import { amountBounds, filterTransactions, lastByBank, options, toCsv, type Filters, type TxRow } from './compute'

// Replays the Python app's recorded output (golden/expected.json) against the TypeScript port.
type Op = [string, unknown[], Record<string, unknown>]
const G = golden as unknown as Record<string, unknown>
const rows = G.txdetails_inputs as TxRow[]
const section = (name: string) => G[`txdetails_${name}`] as Op[]

const ALL: Filters = { banks: options(rows, 'Bank'), categories: options(rows, 'Enhanced_Category'), ...amountBounds(rows), search: '' }
const CASES: [string, Partial<Filters>][] = [
  ['all', {}], ['bank_chase', { banks: ['Chase'] }], ['categories_drop_missing', { categories: ['Food & Dining', 'Shopping'] }],
  ['amount_range', { min: 6, max: 31 }], ['search_description_case_insensitive', { search: 'uber' }], ['search_bank_category', { search: 'dining' }],
  ['search_regex_alternation', { search: 'netflix|shell' }], ['search_dot_matches_all', { search: '.' }], ['search_no_match', { search: 'zzz' }],
  ['search_star_is_regex', { search: 'AMAZON*' }], ['search_missing_category_description_matches', { search: 'odd' }],
]

test.each(CASES)('%s matches the golden output', (name, change) => {
  const ops = section(name)
  const shown = ops.filter((o) => o[0] === 'st.dataframe').map((o) => o[1][0] as { Description: string; Amount: number; Bank: string | null }[])
  const { rows: got } = filterTransactions(rows, { ...ALL, ...change })
  expect(got.map((r) => r.Description)).toEqual(shown[0].map((r) => r.Description))
  expect(got.map((r) => r.Amount)).toEqual(shown[0].map((r) => r.Amount))
  expect(lastByBank(got).map((r) => r.Description)).toEqual(shown[1].map((r) => r.Description))
  // the download button only appears when something matched
  const download = ops.find((o) => o[0] === 'st.download_button')
  expect(download !== undefined).toBe(got.length > 0)
  if (download) {
    const want = String(download[2].data).trim().split('\n').slice(1).map((l) => l.split(','))
    const mine = toCsv(got).trim().split('\n').slice(1).map((l) => l.split(','))
    expect(mine.map((c) => [c[0], c[1], Number(c[5])])).toEqual(want.map((c) => [c[0], c[1], Number(c[5])])) // date, description, amount
  }
})

test('a pattern that is not a valid regular expression is reported, not thrown', () => {
  const r = filterTransactions(rows, { ...ALL, search: 'C++' })
  expect(r.error).toMatch(/not a valid/)
  expect(r.rows).toHaveLength(rows.length) // nothing is filtered by a pattern that cannot be read
})

test('CSV quotes commas, quotes and newlines', () => {
  const row: TxRow = { Date: '2026-01-01T00:00:00.000', Description: 'A, "B"\nC', Category: null, Enhanced_Category: 'X', Sub_Category: null, Amount: 5, Bank: 'Chase' }
  expect(toCsv([row]).split('\n').slice(1).join('\n')).toBe('2026-01-01,"A, ""B""\nC",,X,,5.00,Chase\n')
})

test('options keep first-appearance order and a missing value; empty data has no bounds crash', () => {
  expect(options(rows, 'Bank')).toEqual(['Chase', 'Amex', null, 'Discover'])
  expect(lastByBank([])).toEqual([])
})
