import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import { DuplicatesPanel } from './DuplicatesPanel'
import { defaultChoice, idsToDelete, rowLabel, type Pair, type Row } from './duplicates'

const row = (id: string, amount: number): Row => ({ id, date: '2026-01-12', description: 'COFFEE', amount, bank: 'Capital One', account: null })
const pair = (a: number, b: number): Pair => ({ a: row(`a${a}`, a), b: row(`b${b}`, b) })

test('a negative row next to its positive twin is pre-selected for deletion, either way round', () => {
  expect(defaultChoice(pair(-4.5, 4.5))).toBe('a')
  expect(defaultChoice(pair(4.5, -4.5))).toBe('b')
  expect(defaultChoice(pair(4.5, 4.5))).toBe('keep')
  expect(defaultChoice(pair(-4.5, -4.5))).toBe('keep')
})

test('ids to delete follow the choices, falling back to the defaults, and never include a kept row', () => {
  const pairs = [pair(-4.5, 4.5), pair(15, 15), pair(8, 8), pair(2, -2)]
  expect(idsToDelete(pairs, {})).toEqual(['a-4.5', 'b-2'])
  expect(idsToDelete(pairs, { [pairs[0]!.a.id + pairs[0]!.b.id]: 'keep', [pairs[1]!.a.id + pairs[1]!.b.id]: 'b', [pairs[2]!.a.id + pairs[2]!.b.id]: 'a' })).toEqual(['b15', 'a8', 'b-2'])
})

test('a row is described by date, amount (flagging a negative), bank and account', () => {
  expect(rowLabel(row('x', -4.5))).toBe('2026-01-12, -4.50 (negative), Capital One/—')
  expect(rowLabel({ ...row('x', 4.5), bank: null, account: 'Venture X' })).toBe('2026-01-12, 4.50, —/Venture X')
})

test('the panel is a collapsed review section with a window slider', () => {
  const html = renderToString(<DuplicatesPanel onChanged={() => {}} />).replaceAll('<!-- -->', '')
  for (const t of ['Possible Duplicate Transactions', 'type="range"', 'min="1"', 'max="14"', 'within 2 days']) expect(html).toContain(t)
})
