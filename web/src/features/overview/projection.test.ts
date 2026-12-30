import { describe, expect, it } from 'vitest'
import { projection } from './projection'
import type { OverviewInputs } from './compute'

const rec = (amount: number, category: string | null = null) => ({ amount, frequency: 'Monthly', start_month: null, end_month: null, category })
const inp: OverviewInputs = {
  income: [], adjustments: [],
  payments: [rec(1000, 'Housing'), rec(200, 'Savings')], // Savings is not an expense
  budget: [rec(1500, 'Housing'), rec(600, 'Dining'), rec(300, 'Fun')],
}
// December 2026 has 31 days. Day 10: 310/10 = 31 a day.
const exp = [
  { Date: '2026-12-02', Amount: 200, Enhanced_Category: 'Dining' },
  { Date: '2026-12-09', Amount: 110, Enhanced_Category: 'Fun' },
  { Date: '2026-11-30', Amount: 999, Enhanced_Category: 'Dining' }, // last month: ignored
]
const today = { year: 2026, month: 12, day: 10 }

describe('projection', () => {
  it('does not extrapolate a Fixed budget line (rent that is only a budget item)', () => {
    const i = { ...inp, budget: [{ ...rec(2150, 'Rent'), payment_type: 'Fixed' }, rec(600, 'Dining')] }
    const p = projection(i, [{ Date: '2026-12-01', Amount: 2047.1, Enhanced_Category: 'Rent' }, { Date: '2026-12-02', Amount: 200, Enhanced_Category: 'Dining' }], 2026, 12, today)!
    expect(p.rows.find((r) => r.category === 'Rent')!.projected).toBeCloseTo(2047.1)
    expect(p.rows.find((r) => r.category === 'Dining')!.projected).toBeCloseTo(620)
    expect(p.variableProjected).toBeCloseTo(2047.1 + 620)
  })
  it('counts a part of a prepaid charge once', () => {
    const p = projection(inp, [...exp, { Date: '2026-12-05', Amount: 150, Enhanced_Category: 'Fun', Prepaid: true }], 2026, 12, today)!
    expect(p.variableProjected).toBeCloseTo(310 * 3.1 + 150)
    expect(p.rows.find((r) => r.category === 'Fun')!.projected).toBeCloseTo(110 * 3.1 + 150)
  })
  it('does not scale a bank charge that is the fixed payment itself (rent)', () => {
    const p = projection(inp, [...exp, { Date: '2026-12-01', Amount: 1000, Enhanced_Category: 'Housing' }], 2026, 12, today)!
    expect(p.rows.find((r) => r.category === 'Housing')!.projected).toBe(1000) // not 1000 + 1000 * 3.1
    expect(p.variableProjected).toBeCloseTo(310 * 3.1) // rent is covered by the fixed payment
  })
  it('extrapolates variable spend at the daily pace and counts fixed once', () => {
    const p = projection(inp, exp, 2026, 12, today)!
    expect(p.variableSoFar).toBe(310)
    expect(p.variableProjected).toBeCloseTo(310 * 3.1) // 961
    expect(p.fixed).toBe(1000) // not the Savings payment
    expect(p.budget).toBe(2400)
    expect(p.remaining).toBeCloseTo(2400 - 1000 - 961) // the Overview's definition, with the projected variable
  })
  it('projects each budgeted category: fixed once + variable at pace', () => {
    const rows = projection(inp, exp, 2026, 12, today)!.rows
    const by = Object.fromEntries(rows.map((r) => [r.category, r]))
    expect(by.Housing!.projected).toBe(1000) // fixed only, not scaled
    expect(by.Dining!.projected).toBeCloseTo(620) // 200 * 3.1
    expect(by.Dining!.over).toBeCloseTo(20)
    expect(by.Fun!.projected).toBeCloseTo(341)
    expect(rows[0]!.category).toBe('Fun') // most over budget first (+41)
  })
  it('is hidden before day 5, shown on day 5', () => {
    expect(projection(inp, exp, 2026, 12, { ...today, day: 4 })).toBeNull()
    expect(projection(inp, exp, 2026, 12, { ...today, day: 5 })).not.toBeNull()
  })
  it('is hidden for any month but the current one', () => {
    expect(projection(inp, exp, 2026, 11, today)).toBeNull()
    expect(projection(inp, exp, 2025, 12, today)).toBeNull()
  })
  it('with no spending yet the projection is just the fixed amount', () => {
    const p = projection(inp, [], 2026, 12, today)!
    expect(p.variableProjected).toBe(0)
    expect(p.remaining).toBe(1400)
  })
})
