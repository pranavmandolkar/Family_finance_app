import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import { MonthlySummaryView } from './MonthlySummaryPage'
import { demo } from './demo'

// Server-render smoke test on the demo data: headline numbers match golden/monthly_summary_full.
// (The chart needs a browser to size itself, so it is not covered here.)
test('Monthly Summary page renders the golden metrics', () => {
  const html = renderToString(<MonthlySummaryView data={demo} source="demo" />).replaceAll('<!-- -->', '')
  for (const text of ['$1,075.41', '$537.71', '>11<', 'Start Date', 'End Date', 'Monthly Expenses by Category', 'Jan 2026', 'Feb 2026'])
    expect(html).toContain(text)
})
