import { expect, test } from 'vitest'
import { accountLabel, lastEntered, savedBalance, sourceLabel, thisMonth } from './manage'

test('labels: account, source, and how recent the last balance is', () => {
  expect(accountLabel({ bank_name: 'Fidelity', account_name: 'Pat 401k' })).toBe('Fidelity - Pat 401k')
  expect([sourceLabel({ source: 'simplefin' }), sourceLabel({ source: 'manual' }), sourceLabel({ source: '' })]).toEqual(['SimpleFIN', 'Manual', 'Manual'])
  expect(lastEntered({ last_month: '2026-03-01' })).toBe('Mar 2026')
  expect(lastEntered({ last_month: null })).toBe('No entries yet')
})

test('the form is pre-filled with the balance already saved for that account and month', () => {
  const balances = [{ id: 'a', account_id: 'x', month: '2026-01-01', balance: 100 }, { id: 'b', account_id: 'y', month: '2026-01-01', balance: 7 }, { id: 'c', account_id: 'x', month: '2026-02-01', balance: 0 }]
  expect(savedBalance(balances, 'x', '2026-01')).toBe(100)
  expect(savedBalance(balances, 'x', '2026-02')).toBe(0) // a saved zero is still saved
  expect(savedBalance(balances, 'x', '2026-03')).toBeNull()
  expect(thisMonth(new Date(2026, 0, 31))).toBe('2026-01')
})
