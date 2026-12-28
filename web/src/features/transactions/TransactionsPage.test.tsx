import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import { demo } from './demo'
import { TransactionsView } from './TransactionsPage'

// Server-render smoke test on the demo rows (clicks need a browser; the filtering is tested against the golden output in compute.test.ts).
test('Transactions page renders the sections, filters, a regular row and the last-by-bank table', () => {
  const html = renderToString(<TransactionsView data={demo} source="demo" />).replaceAll('<!-- -->', '')
  for (const text of ['Transactions', 'Category Management', 'Transactions Files Upload', 'Filter by Bank (4 of 4)', '(none)', 'Search Transactions',
    'UBER *TRIP', '$18.40', '-$35.00', '11 transactions', 'Last Transaction by Bank', 'OTHER BANK SAME DAY', 'Download Filtered Transactions as CSV'])
    expect(html).toContain(text)
})

// Rows from the API carry an id, which is what makes them selectable for delete; the demo rows have none, so nothing can be deleted there.
test('rows with ids can be selected for delete; demo rows cannot', () => {
  const live = renderToString(<TransactionsView data={demo.map((r, i) => ({ ...r, id: `id${i}` }))} source="live" />).replaceAll('<!-- -->', '')
  expect(live).toContain('Select every row on this page')
  expect(live).toContain('Select UBER *TRIP, ')
  expect(live).not.toContain('my share')
  const shared = renderToString(<TransactionsView data={demo.map((r, i) => ({ ...r, id: `id${i}`, Share: i === 0 ? 5 : i === 1 ? 0 : null }))} source="live" />).replaceAll('<!-- -->', '')
  expect(shared).toContain('my share $5.00')
  expect(shared).toContain('not counted')
  expect(live).not.toContain('selected')
  expect(renderToString(<TransactionsView data={demo} source="demo" />)).not.toContain('Select every row')
})
