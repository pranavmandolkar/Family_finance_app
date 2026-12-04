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
