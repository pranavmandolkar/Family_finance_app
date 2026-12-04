import { expect, test } from 'vitest'
import { bankLines, comboLabel, needsSignFix } from './banks'

const c = (bank: string, account: string, count: number, last: string, simplefin = false) => ({ bank, account, count, last, simplefin })

test('a bank with two named accounts is split; a blank manual row and one synced account are one line', () => {
  expect(bankLines([
    c('Capital One', '', 1, '2026-01-11', true), c('Capital One', 'Savor (1)', 2, '2026-01-12', true), c('Capital One', 'Venture X (4688)', 3, '2026-01-20', true),
    c('Discover', '', 3, '2026-01-21'), c('Chase', '', 2, '2026-02-01'), c('Chase', 'Sapphire', 4, '2026-02-09', true),
  ])).toEqual([
    { bank: 'Capital One', account: '', count: 1, last: '2026-01-11', source: 'SimpleFIN' },
    { bank: 'Capital One', account: 'Savor (1)', count: 2, last: '2026-01-12', source: 'SimpleFIN' },
    { bank: 'Capital One', account: 'Venture X (4688)', count: 3, last: '2026-01-20', source: 'SimpleFIN' },
    { bank: 'Discover', account: '', count: 3, last: '2026-01-21', source: 'Manual' },
    { bank: 'Chase', account: '', count: 6, last: '2026-02-09', source: 'SimpleFIN' },
  ])
  expect(comboLabel({ bank: 'Discover', account: '' })).toBe('Discover / —')
})

test('only a mostly-negative account is flagged for a sign fix', () => {
  expect([[3, 1], [2, 2], [0, 5], [0, 0], [1, 0]].map(([negative, positive]) => needsSignFix({ account: 'A', negative: negative!, positive: positive! }))).toEqual([true, false, false, false, true])
})
