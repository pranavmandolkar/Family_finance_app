import { expect, test } from 'vitest'
import { changes, removals, type Acct, type Draft } from './routing'

const a = (id: string, over: Partial<Acct> = {}): Acct => ({ id, name: `Acct ${id}`, org: 'Chase', custom_bank: '', net_worth: true, transactions: true, stale: false, ...over })
const d = (over: Partial<Draft> = {}): Draft => ({ net_worth: true, transactions: true, custom_bank: '', ...over })

test('only changed fields of changed accounts are sent; label spaces are trimmed; no edits means nothing to save', () => {
  const accts = [a('A'), a('B', { custom_bank: 'Mine' }), a('C', { net_worth: false })]
  expect(changes(accts, { A: d(), B: d({ custom_bank: ' Mine ' }), C: d({ net_worth: false }) })).toEqual([])
  expect(changes(accts, { A: d({ transactions: false, custom_bank: ' X ' }), B: d({ custom_bank: '' }), C: d({ net_worth: true }) })).toEqual([
    { id: 'A', transactions: false, custom_bank: 'X' }, { id: 'B', custom_bank: '' }, { id: 'C', net_worth: true },
  ])
})

test('the warning lists what is deleted now, and nothing for switching on or relabelling', () => {
  const accts = [a('A'), a('B', { net_worth: false, transactions: false })]
  expect(removals(accts, { A: d({ net_worth: false, transactions: false }), B: d() })).toEqual(['Acct A: its Net Worth entry and balances', 'Acct A: its synced transactions'])
  expect(removals(accts, { A: d({ custom_bank: 'New' }), B: d() })).toEqual([])
})
