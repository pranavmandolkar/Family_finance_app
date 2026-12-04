import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import { BanksPanel } from './BanksPanel'

// Server render never runs the fetch, so this pins "nothing until the API has banks".
test('renders nothing before the bank list arrives', () => {
  expect(renderToString(<BanksPanel onChanged={() => {}} />)).toBe('')
})
