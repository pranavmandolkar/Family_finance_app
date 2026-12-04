import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import { OverviewView } from './OverviewPage'
import { DEMO_MONTH, demo } from './demo'

// Server-render smoke test on the demo month (Feb 2026): headline numbers match golden/overview_2026_02.
// (Charts need a browser to size themselves, so they are not covered here.)
test('Overview page renders the golden headline numbers and category table', () => {
  const html = renderToString(<OverviewView data={demo} source="demo" start={DEMO_MONTH} />).replaceAll('<!-- -->', '')
  for (const text of ['February 2026', '$9,166.67', 'Based on 2 active income sources', '$1,900.00', '$89.04', '-$200.00', '-$1,147.37', 'Over budget', '$6,977.63', 'Surplus', 'Housing', 'Variance = Budget − Expenses'])
    expect(html).toContain(text)
})
