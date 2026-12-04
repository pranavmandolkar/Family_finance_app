import { expect, test } from 'vitest'
import type { Item } from './client'
import { blank, fromItem, toBody } from './form'

const item = (o: Partial<Item>): Item => ({ id: 'x', description: null, person: null, income_source: null, amount: 0, frequency: 'Monthly', category: null, sub_category: null, payment_type: null, start_month: null, end_month: null, ...o })

test('opening an item for edit and saving unchanged sends back exactly what was there', () => {
  const pay = item({ description: 'Rent', amount: 1800.5, frequency: 'Quarterly', category: 'Mortgage', sub_category: 'General', payment_type: 'Variable', start_month: '2026-01-01', end_month: '2026-12-31' })
  expect(toBody(fromItem(pay))).toMatchObject({ description: 'Rent', amount: 1800.5, frequency: 'Quarterly', category: 'Mortgage', sub_category: 'General', payment_type: 'Variable', start_month: '2026-01-01', end_month: '2026-12-31' })
  const inc = item({ person: 'Pranav', income_source: 'Salary', amount: 4000, frequency: 'Bi-weekly', start_month: '2025-01-01' })
  expect(toBody(fromItem(inc))).toMatchObject({ person: 'Pranav', income_source: 'Salary', amount: 4000, frequency: 'Bi-weekly', start_month: '2025-01-01', end_month: null })
})

test('no end date means null, and an item with no start gets this month rather than a blank', () => {
  expect(toBody({ ...blank(), hasEnd: false, end_month: '2030-01-01' }).end_month).toBeNull()
  expect(toBody({ ...blank(), hasEnd: true, end_month: '2030-01-01' }).end_month).toBe('2030-01-01')
  expect(fromItem(item({ start_month: null })).start_month).toMatch(/^\d{4}-\d{2}-01$/)
})

test('the amount is sent as a number; a blank amount becomes 0, which the API rejects', () => {
  expect(toBody({ ...blank(), amount: '12.50' }).amount).toBe(12.5)
  expect(toBody(blank()).amount).toBe(0)
})
