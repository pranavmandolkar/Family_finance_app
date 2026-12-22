import { readFileSync } from 'node:fs'
import { expect, test } from 'vitest'
import golden from '../../../golden/expected.json'
import { categorizer, type Mapping, type Rule } from './categorize'
import { parseCsv } from './csv'
import { merge, type Added, type Batch, type Stored } from './merge'

const G = golden as unknown as Record<string, { csv: string }>
const read = (f: string) => parseCsv(readFileSync(new URL(`../../../Budget_101/core_app_data/${f}`, import.meta.url), 'utf8')).rows
const categorize = categorizer(
  read('vendor_rules.csv').map((r): Rule => ({ pattern: r.vendor_pattern!, category: r.category, subcategory: r.subcategory })),
  read('Spend_categories.csv').map((r): Mapping => ({ description: r.Description!, category: r['Changed_Category'], subcategory: r['Changed_Sub-Category'] })),
)

let n = 0
const stored = (date: string, description: string | null, amount: number, bank: string, account = '', simplefinId = ''): Stored =>
  ({ id: `row${++n}`, date, description, amountCents: Math.round(amount * 100), bank, account, simplefinId })
const sf = (date: string, description: string, amount: number, id: string, bank = 'Capital One'): Batch =>
  ({ date, description, category: null, amount, bank, isReturn: false, account: 'Venture X (4688)', simplefinId: id })

/** Apply a merge result to the stored rows, as the endpoint will, and describe what is left. */
function apply(existing: Stored[], batch: Batch[], bank: string | null, aliases: Record<string, string> = {}) {
  const { add, remove } = merge(existing, batch, bank, aliases, categorize)
  const left: (Stored | Added)[] = [...existing.filter((s) => !remove.includes(s.id)), ...add]
  return left.map((r) => ('amountCents' in r
    ? [r.date, r.description, r.amountCents / 100, r.bank, r.account, r.simplefinId] : [r.date, r.description, r.amount, r.bank, r.account, r.simplefinId]))
    .sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)))
}
/** The same view of a golden's resulting CSV. */
function recorded(name: string) {
  return parseCsv(G[name]!.csv).rows
    .map((r) => [r.Date!.slice(0, 10), r.Description, Number(r.Amount), r.Bank, r.Account ?? '', r.SimpleFIN_ID ?? ''])
    .sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)))
}
const cat = (rows: Added[]) => rows.map((r) => [r.description, r.categoryGroup, r.enhancedCategory, r.subCategory])

const first = [sf('2026-01-10', 'UBER *TRIP', 18.4, 's1'), sf('2026-01-10', 'UBER *TRIP', 18.4, 's2'), sf('2026-01-11', 'COFFEE', 4.5, 's3')]

test('first sync stores all three, including two identical charges on one day', () => {
  expect(apply([], first, 'Capital One')).toEqual(recorded('importer_merge_sf_first_sync'))
})

test('second sync: same id replaces (amount revised), a re-issued id replaces the old row, a new row is added', () => {
  const second = [sf('2026-01-10', 'UBER *TRIP', 19, 's1'), sf('2026-01-12', 'COFFEE', 4.5, 's9'), sf('2026-01-15', 'BOOKSTORE', 30, 's4')]
  const existing = first.map((b) => stored(b.date, b.description, b.amount, b.bank, b.account, b.simplefinId))
  expect(apply(existing, second, 'Capital One')).toEqual(recorded('importer_merge_sf_second_sync_upsert_and_reissue'))
})

test('a sync of a charge that a manual upload already holds (no id, no account) is stored next to it', () => {
  const manual = stored('2026-01-10', 'UBER *TRIP', 18.4, 'Capital One')
  expect(apply([manual], first.slice(0, 1), 'Capital One')).toEqual(recorded('importer_merge_sf_after_manual_upload_same_charge'))
})

test('a bank alias relabels the rows and the bank being merged', () => {
  expect(apply([], [sf('2026-01-10', 'UBER *TRIP', 18.4, 's1', 'Venture X')], 'Venture X', { 'Venture X': 'Capital One' }))
    .toEqual(recorded('importer_merge_with_bank_alias'))
})

test('categories on the added rows match the recorded ones', () => {
  const { add } = merge([], first, 'Capital One', {}, categorize)
  const want = parseCsv(G.importer_merge_sf_first_sync!.csv).rows.map((r) => [r.Description, r['Category Group'], r.Enhanced_Category, r.Sub_Category])
  expect(cat(add)).toEqual(want)
})

test('a first manual upload is added whole', () => {
  const up = [{ date: '2026-01-05', description: 'AMAZON MKTPLACE PMTS', category: 'Merchandise', amount: 42.17, bank: 'Discover', isReturn: false },
    { date: '2026-01-09', description: 'REFUND AMAZON', category: 'Merchandise', amount: -42.17, bank: 'Discover', isReturn: false },
    { date: '2026-01-12', description: 'NETFLIX.COM', category: 'Services', amount: 15.49, bank: 'Discover', isReturn: false }]
  const left = apply([], up, 'Discover')
  expect(left.map((r) => r.slice(0, 4))).toEqual(recorded('importer_merge_upload_first').map((r) => r.slice(0, 4)))
  expect(cat(merge([], up, 'Discover', {}, categorize).add)).toEqual(
    parseCsv(G.importer_merge_upload_first!.csv).rows.map((r) => [r.Description, r['Category Group'], r.Enhanced_Category, r.Sub_Category]))
})

// The recorded run of this case crashed in the old app under pandas 3, so these follow the documented intent instead.
test('uploading the same file again adds nothing, but a same-day repeat inside one file is kept', () => {
  const row = { date: '2026-01-21', description: 'NETFLIX.COM', category: 'Services', amount: 15.49, bank: 'Discover', isReturn: false }
  const once = merge([], [row, row], 'Discover', {}, categorize)
  expect(once.add).toHaveLength(2)
  const existing = once.add.map((r) => stored(r.date, r.description, r.amount, r.bank))
  expect(merge(existing, [row, row], 'Discover', {}, categorize)).toMatchObject({ add: [], remove: [] })
})

test('exact-match dedup is limited to the bank being merged and to dates in the batch', () => {
  const row = { date: '2026-01-21', description: 'NETFLIX.COM', category: null, amount: 15.49, bank: 'Discover', isReturn: false }
  const m = (existing: Stored[], b = row) => merge(existing, [b], b.bank, {}, categorize).add.length
  expect(m([stored('2026-01-21', 'NETFLIX.COM', 15.49, 'Discover')])).toBe(0)
  expect(m([stored('2026-01-22', 'NETFLIX.COM', 15.49, 'Discover')])).toBe(1) // other date
  expect(m([stored('2026-01-21', 'NETFLIX.COM', 15.5, 'Discover')])).toBe(1) // other amount
  expect(m([stored('2026-01-21', 'NETFLIX.COM', 15.49, 'Discover', 'Card 2')])).toBe(1) // other account
  expect(merge([stored('2026-01-21', 'NETFLIX.COM', 15.49, 'Other')], [row], null, {}, categorize).add).toHaveLength(1) // no bank given
})

test('the 2-day window and the account decide what a charge replaces', () => {
  const old = (date: string, amount = 4.5, account = 'Venture X (4688)', description: string | null = 'COFFEE') => stored(date, description, amount, 'Capital One', account, 'old')
  const removed = (s: Stored) => merge([s], [sf('2026-01-12', 'COFFEE', 4.5, 'new')], 'Capital One', {}, categorize).remove.length
  expect(removed(old('2026-01-10'))).toBe(1) // exactly 2 days
  expect(removed(old('2026-01-14'))).toBe(1)
  expect(removed(old('2026-01-09'))).toBe(0) // 3 days
  expect(removed(old('2026-01-12', 4.51))).toBe(0)
  expect(removed(old('2026-01-12', 4.5, 'Other card'))).toBe(0)
  expect(removed(old('2026-01-12', 4.5, 'Venture X (4688)', null))).toBe(0)
  // an upload with no account never replaces anything this way
  const manual = { date: '2026-01-12', description: 'COFFEE', category: null, amount: 4.5, bank: 'Capital One', isReturn: false }
  expect(merge([old('2026-01-12')], [manual], 'Capital One', {}, categorize).remove).toEqual([])
})

test('rows carrying another bank than the one being merged are not checked for exact duplicates', () => {
  const row = { date: '2026-01-21', description: 'NETFLIX.COM', category: null, amount: 15.49, bank: 'Discover', isReturn: false }
  expect(merge([stored('2026-01-21', 'NETFLIX.COM', 15.49, 'Discover')], [row], 'Elsewhere', {}, categorize).add).toHaveLength(1)
})

test('a charge with no description never replaces a stored charge with none', () => {
  const none = { date: '2026-01-12', description: null, category: null, amount: 4.5, bank: 'Capital One', isReturn: false, account: 'Venture X (4688)', simplefinId: 'n' }
  expect(merge([stored('2026-01-12', null, 4.5, 'Capital One', 'Venture X (4688)', 'old')], [none], 'Capital One', {}, categorize).remove).toEqual([])
})
