import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import { NetWorthView } from './NetWorthPage'
import { demo } from './demo'

// Server-render smoke test: the page mounts on the demo data and shows the golden headline numbers.
// (Charts need a browser to size themselves, so they are not covered here.)
test('Net Worth page renders the golden KPIs, breakdown table and trend table', () => {
  const html = renderToString(<NetWorthView data={demo} source="demo" />).replaceAll('<!-- -->', '') // React splits adjacent text nodes with comments
  for (const text of ['$250,200', '$111,200', '$139,000', '44% of total', '56% of total', 'Fidelity', 'By Account Type', 'Net Worth Over Time (Monthly)'])
    expect(html).toContain(text)
  expect(html).toContain('Total net worth went from $200,000 in Nov 2025 to $250,200 in Feb 2026.')
})
