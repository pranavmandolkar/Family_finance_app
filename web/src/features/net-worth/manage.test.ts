import { describe, expect, it, test } from 'vitest'
import { accountLabel, duplicateAccounts, lastEntered, savedBalance, sourceLabel, thisMonth, type Acct } from './manage'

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

const ac = (id: string, name: string, over: Partial<Acct> = {}): Acct => ({ id, bank_name: 'T. Rowe', account_type: 'Other', account_name: name, owner: '', source: 'simplefin', simplefin_account_id: `sf-${id}`, last_month: '2026-12-01', last_balance: 1526.3, ...over })
describe('duplicateAccounts', () => {
  const a = ac('a', 'JONES 401(K) RETIREMENT (1177727258)'), b = ac('b', 'JONES 401(K) RETIREMENT')
  it('flags the same account listed twice and keeps the one with the account number', () => {
    const [g] = duplicateAccounts([b, a])
    expect(g!.keep.id).toBe('a'); expect(g!.extra.map((x) => x.id)).toEqual(['b'])
  })
  it('needs the same bank, month and balance, and a real balance', () => {
    expect(duplicateAccounts([a, ac('b', b.account_name, { bank_name: 'Fidelity' })])).toEqual([])
    expect(duplicateAccounts([a, ac('b', b.account_name, { last_balance: 1526.31 })])).toEqual([])
    expect(duplicateAccounts([a, ac('b', b.account_name, { last_month: '2026-11-01' })])).toEqual([])
    expect(duplicateAccounts([ac('a', 'Savings (1234)', { last_balance: 0 }), ac('b', 'Savings', { last_balance: 0 })])).toEqual([])
  })
  it('does not merge different accounts that merely start alike', () => {
    expect(duplicateAccounts([ac('a', 'Roth IRA'), ac('b', 'Rollover IRA')])).toEqual([])
  })
})
