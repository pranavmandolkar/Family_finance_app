import { expect, test } from 'vitest'
import golden from '../../../golden/expected.json'
import { loadBankFile, LoadError, type BankKind, type Incoming } from './loaders'

// Replays the Python app's recorded output (golden/expected.json): the same bank files, the same rows.
const G = golden as unknown as Record<string, any>
const FILES = G.importer_fixtures as Record<string, string>
const KIND: Record<string, BankKind> = {
  load_discover_data: 'discover', load_old_bilt_data: 'old_bilt', load_capital_one_data: 'capital_one',
  load_saver_one_data: 'saver_one', load_best_buy_data: 'best_buy', load_bilt_data: 'bilt',
}
const FOLDER: Record<string, string> = { discover: 'discover', old_bilt: 'old_bilt', capital_one: 'Venture_X', saver_one: 'Saver_one', best_buy: 'BestBuy', bilt: 'Bilt' }

const sections = Object.keys(G).filter((k) => k.startsWith('importer_loader_')).map((k) => {
  const m = /^importer_loader_(load_\w+?_data)_(.+)$/.exec(k)!
  return { key: k, fn: m[1], file: m[2] }
})

// Recorded outputs we deliberately do not reproduce: the app took a card number for the amount (see the test below).
const REFUSED = new Set(['importer_loader_load_capital_one_data_c_noamount.csv'])

type Row = { Date: string | null; Description: string | null; Category?: string | null; Amount: number | null; Is_Return: boolean }

test.each(sections)('$key matches the golden output', ({ key, fn, file }) => {
  const want = G[key] as { ok?: Row[]; error?: string }
  const kind = KIND[fn]
  const text = FILES[`${FOLDER[kind]}/${file}`]
  if (text === undefined) { // the app's "file not found" case: an empty result (the upload screen never offers a missing file)
    expect(want.ok).toEqual([])
    return
  }
  // What the old app crashed on, we refuse with a message; what it left blank, we skip and report; the rest must match row for row.
  if (want.error || REFUSED.has(key)) { expect(() => loadBankFile(kind, text, file)).toThrow(LoadError); return }
  const got = loadBankFile(kind, text, file)
  const kept = want.ok!.filter((r) => r.Amount !== null && r.Date !== null)
  expect(got.rows.length + got.skipped.length).toBe(want.ok!.length)
  expect(got.rows.length).toBe(kept.length)
  got.rows.forEach((r: Incoming, i) => {
    expect(r.date).toBe(kept[i].Date!.slice(0, 10))
    expect(r.description).toBe(kept[i].Description)
    expect(r.category).toBe(kept[i].Category ?? null)
    expect(r.amount).toBeCloseTo(kept[i].Amount!, 9)
    expect(r.isReturn).toBe(kept[i].Is_Return)
  })
})

const load = (kind: BankKind, text: string, file = 'f.csv') => loadBankFile(kind, text, file)

test('rows the old app left blank are skipped with a reason, not stored', () => {
  const r = load('old_bilt', FILES['old_bilt/o_bad.csv'])
  expect(r.rows.map((x) => x.description)).toEqual(['GOOD ROW'])
  expect(r.skipped).toEqual([{ line: 3, reason: 'no usable amount' }, { line: 4, reason: 'no usable amount' }])
  expect(load('capital_one', FILES['Venture_X/c_variants.csv']).skipped).toEqual([{ line: 3, reason: 'unreadable date' }])
})

test('Capital One with no date or no amount column is refused (the app dated rows "now" or took a card number as the amount)', () => {
  expect(() => load('capital_one', 'Description,Debit\nWHEN,9.99\n')).toThrow(/no date column/)
  expect(() => load('capital_one', FILES['Venture_X/c_noamount.csv'])).toThrow(/no amount column/)
  expect(load('capital_one', 'Transaction Date,Description,Debit,Credit\n').rows).toEqual([]) // an empty file is just empty
})

test('files that would not read are refused with a message naming the problem', () => {
  expect(() => load('discover', 'Date,Amount\n1,2\n')).toThrow(/no "Trans. Date" or "Description" column/)
  expect(() => load('discover', FILES['discover/d_commas.csv'])).toThrow(/Line 2.*not a number/)
  expect(() => load('discover', FILES['discover/d_baddate.csv'])).toThrow(/Line 2.*not a date/)
  expect(() => load('discover', 'Trans. Date,Description,Amount\n02/30/2026,X,1\n')).toThrow(/not a date/) // a day that does not exist
})

test('a byte-order mark, Windows line endings and quoted commas are fine', () => {
  const r = load('discover', '﻿Trans. Date,Description,Amount,Category\r\n01/05/2026,"COMMA, INC",10.50,Dining\r\n')
  expect(r.rows).toEqual([{ date: '2026-01-05', description: 'COMMA, INC', category: 'Dining', amount: 10.5, bank: 'Discover', isReturn: false }])
})

test('each bank keeps its own sign convention', () => {
  expect(load('discover', 'Trans. Date,Description,Amount\n01/05/2026,X,-5\n').rows[0]).toMatchObject({ amount: -5, isReturn: false }) // a credit, not flagged
  expect(load('old_bilt', 'Transaction Date,Description,Debit/Credit\n01/05/2026,X,-5\n01/06/2026,Y,7\n').rows).toMatchObject([{ amount: 5, isReturn: false }, { amount: -7, isReturn: true }])
  expect(load('best_buy', 'Transaction Date\tDescription\tDebit/Credit\n01/05/2026\tX\t-$5\n').rows[0]).toMatchObject({ amount: -5, isReturn: true })
  expect(load('bilt', 'Transaction Date,Description,Amount\n2026-01-05,X,-5\n').rows[0]).toMatchObject({ amount: -5, isReturn: true })
  expect(load('saver_one', 'Transaction Date,Description,Debit,Credit\n2026-01-05,X,,5\n').rows[0]).toMatchObject({ amount: -5, isReturn: true })
  expect(load('capital_one', 'Date,Description,Debit,Credit\n2026-01-05,X,12,12\n2026-01-06,Y,,500\n').rows).toMatchObject([{ amount: 0, isReturn: true }, { amount: -500, isReturn: false }])
})

test('boundaries: zero is never a return; unequal debit and credit are not a return; padding and signs in numbers are read', () => {
  expect(load('best_buy', 'Transaction Date\tDescription\tDebit/Credit\n01/05/2026\tX\t0.00\n').rows[0]).toMatchObject({ amount: 0, isReturn: false })
  expect(load('bilt', 'Transaction Date,Description,Amount\n2026-01-05,X,0\n').rows[0]).toMatchObject({ isReturn: false })
  expect(load('old_bilt', 'Transaction Date,Description,Debit/Credit\n01/05/2026,X,0\n').rows[0]).toMatchObject({ isReturn: false })
  expect(load('saver_one', 'Transaction Date,Description,Debit,Credit\n2026-01-05,X,5,0\n').rows[0]).toMatchObject({ amount: 5, isReturn: false })
  expect(load('capital_one', 'Date,Description,Debit,Credit\n2026-01-05,X,12,5\n').rows[0]).toMatchObject({ amount: 7, isReturn: false })
  expect(load('discover', 'Trans. Date,Description,Amount\n01/05/2026,X, 42.17 \n01/06/2026,Y,+5\n01/07/2026,Z,5.\n').rows.map((r) => r.amount)).toEqual([42.17, 5, 5])
})

test('Capital One without a description column uses the file name, as the app does', () => {
  expect(load('capital_one', 'Date,Debit\n2026-01-05,5\n', 'march.csv').rows[0].description).toBe('Transaction from march.csv')
})
