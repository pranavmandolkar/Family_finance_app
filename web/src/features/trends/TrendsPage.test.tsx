import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import { TrendsView } from './TrendsPage'
import { demo } from './demo'

// Server-render smoke test on the multi-year demo data: numbers match golden/trends_multi_year.
// (Charts need a browser to size themselves, so they are not covered here.)
test('Trends page renders the golden monthly totals, year-over-year section and weekday table', () => {
  const html = renderToString(<TrendsView data={demo} source="demo" />).replaceAll('<!-- -->', '')
  for (const text of ['Monthly Spending Trend', '$986.37', '$315.49', 'Year-over-Year Comparison', 'Spending by Day of Week', '$166.74', 'Tuesday', '$507.80'])
    expect(html).toContain(text)
})
