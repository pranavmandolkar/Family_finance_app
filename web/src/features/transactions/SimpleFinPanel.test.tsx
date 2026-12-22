import { renderToString } from 'react-dom/server'
import { expect, test } from 'vitest'
import { SimpleFinPanel } from './SimpleFinPanel'

// Server render never runs the status fetch, so this only pins the "hidden until the API says it is linked" rule.
test('renders nothing until the API reports a link', () => {
  expect(renderToString(<SimpleFinPanel onSynced={() => {}} />)).toBe('')
})
