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

test('the projection card shows for the current month from day 5, and never otherwise', () => {
  const html = (day: number, month = DEMO_MONTH.month) =>
    renderToString(<OverviewView data={demo} source="demo" start={DEMO_MONTH} today={{ year: DEMO_MONTH.year, month, day }} />).replaceAll('<!-- -->', '')
  expect(html(15)).toContain('Where this month will land')
  expect(html(15)).toContain('Projected variable')
  expect(html(4)).not.toContain('Where this month will land')
  expect(html(15, DEMO_MONTH.month + 1)).not.toContain('Where this month will land')
})

test('the "What changed" panel shows on live data only', () => {
  const html = (source: 'live' | 'demo') => renderToString(<OverviewView data={demo} source={source} start={DEMO_MONTH} />)
  expect(html('live')).toContain('What changed')
  expect(html('demo')).not.toContain('What changed')
})
