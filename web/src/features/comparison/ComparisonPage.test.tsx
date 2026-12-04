import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import ComparisonPage from './ComparisonPage'

// Server-render smoke test on the demo data: figures match golden/comparison_jan_vs_feb.
// (Charts need a browser to size themselves, and clicks need one too, so those are not covered here.)
test('Comparison page renders the golden January vs February breakdown', () => {
  const html = renderToString(<ComparisonPage />).replaceAll('<!-- -->', '')
  for (const text of [
    'Category Comparison: 2026-01 vs 2026-02', 'Food &amp; Dining: $31.25 increase (0.0%)', 'SOME LOCAL DINER',
    'Travel: $680.00 decrease (-100.0%)', 'UNITED AIRLINES', 'No longer spending at', 'Transaction frequency: 0 → 1 transactions',
    'Category Spending Trends',
  ]) expect(html).toContain(text)
})
