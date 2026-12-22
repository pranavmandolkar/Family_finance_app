import { expect, test } from 'vitest'
import { formatMoney } from './money'

test('money formatting fixes the old $-157.83 and $nan quirks', () => {
  expect(formatMoney(1234.5)).toBe('$1,234.50')
  expect(formatMoney(-157.83)).toBe('-$157.83')
  expect(formatMoney(0)).toBe('$0.00')
  expect(formatMoney(NaN)).toBe('—')
  expect(formatMoney(undefined)).toBe('—')
})
