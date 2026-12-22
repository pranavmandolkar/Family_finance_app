import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import { CategoryView } from './CategoryPage'
import { DEMO_TODAY, demo } from './demo'

// Server-render smoke test on the demo data (All Time, Categories Only): numbers match golden/category_all_time.
// (Charts need a browser to size themselves, so they are not covered here.)
test('Expense by Category page renders the golden totals and the merchants section', () => {
  const html = renderToString(<CategoryView data={demo} source="demo" today={DEMO_TODAY} />).replaceAll('<!-- -->', '')
  for (const text of ['Travel', '$680.00', '63.2%', '$1,075.41', 'Number of Transactions', 'Top Merchants by Selected Category', 'Top 10 Merchants in Travel', 'Select Time Filter Type'])
    expect(html).toContain(text)
})
