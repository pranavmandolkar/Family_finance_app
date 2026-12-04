import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import type { Data } from './client'
import { InputsView } from './InputsPage'

const data: Data = {
  income: [{ id: 'income_1', description: null, person: 'Pranav', income_source: 'Salary', amount: 4000, frequency: 'Bi-weekly', category: null, sub_category: null, payment_type: null, start_month: '2025-01-01', end_month: null }],
  payments: [{ id: 'payment_1', description: 'Rent', amount: 1800.5, frequency: 'Monthly', person: null, income_source: null, category: 'Mortgage', sub_category: 'General', payment_type: 'Fixed', start_month: '2026-01-01', end_month: '2026-12-31' }],
  budget: [], adjustments: [],
  categories: { recurring: ['Mortgage', 'Pets'], budget: ['Dining'], subcategories: { Pets: ['Vet'] } },
}

// Server-render smoke test (clicks and forms need a browser; the form logic is tested in form.test.ts and the rules in the API tests).
test('Inputs page lists every section, the rows, and the category manager', () => {
  const html = renderToString(<InputsView initial={data} />).replaceAll('<!-- -->', '')
  for (const text of ['Income Sources', 'Recurring Payments', 'Monthly Budget', 'One Time Adjustments', 'Manage Categories', 'Pranav', 'Salary', '$4,000.00', 'Bi-weekly',
    'Rent', '$1,800.50', 'Mortgage', '2026-12-31', 'Edit Rent', 'Delete Rent', 'Mortgage, Pets', 'Add Income Source', 'Add One Time Adjustment'])
    expect(html).toContain(text)
  expect(html).toContain('None yet.') // empty sections say so
})
