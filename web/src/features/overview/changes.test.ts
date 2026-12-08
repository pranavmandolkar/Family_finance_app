import { describe, expect, it } from 'vitest'
import { categoryMoves, unusualTransactions, vendorKey, type Spend } from './changes'

const today = { year: 2026, month: 12, day: 10 } // last complete month: Nov; baseline: Aug, Sep, Oct
const e = (Date: string, Amount: number, cat: string | null = 'Dining', Description = 'X'): Spend => ({ Date, Amount, Enhanced_Category: cat, Description })
// Dining baseline: 200 a month for Aug-Oct (avg 200).
const base = [e('2026-08-05', 200), e('2026-09-05', 200), e('2026-10-05', 200)]

describe('categoryMoves', () => {
  it('reports a rise and a drop, biggest dollars first, with the percentage', () => {
    const m = categoryMoves([...base, e('2026-11-05', 400), ...['2026-08-06', '2026-09-06', '2026-10-06'].map((d) => e(d, 200, 'Fun')), e('2026-11-06', 100, 'Fun')], today)
    expect(m.map((x) => x.category)).toEqual(['Dining', 'Fun'])
    expect(m[0]).toMatchObject({ last: 400, avg: 200, delta: 200, pct: 100 })
    expect(m[1]!.delta).toBe(-100)
  })
  it('needs $50 and 25%: both edges are inclusive, one below is out', () => {
    expect(categoryMoves([...base, e('2026-11-05', 250)], today)).toHaveLength(1) // +50, 25%
    expect(categoryMoves([...base, e('2026-11-05', 249)], today)).toHaveLength(0) // +49
    const big = [e('2026-08-05', 400), e('2026-09-05', 400), e('2026-10-05', 400)]
    expect(categoryMoves([...big, e('2026-11-05', 500)], today)).toHaveLength(1) // +100, 25%
    expect(categoryMoves([...big, e('2026-11-05', 499)], today)).toHaveLength(0) // +99, 24.75%
  })
  it('a category with nothing in the baseline is "new" (pct null)', () => {
    const m = categoryMoves([...base, e('2026-11-05', 120, 'Travel')], today)
    expect(m.find((x) => x.category === 'Travel')).toMatchObject({ pct: null, delta: 120 })
  })
  it('ignores the current partial month and months outside the window; needs history back to the baseline', () => {
    expect(categoryMoves([...base, e('2026-11-05', 200), e('2026-12-02', 900)], today)).toHaveLength(0) // December is partial, not "last"
    expect(categoryMoves([e('2026-09-05', 200), e('2026-10-05', 200), e('2026-11-05', 900)], today)).toEqual([]) // history starts after Aug
    expect(categoryMoves([e('2026-07-05', 900, 'Dining'), ...base, e('2026-11-05', 200)], today)).toEqual([]) // July is outside the baseline, nothing moved
  })
  it('uncategorized rows are skipped and the list is capped at 5', () => {
    const many = ['A', 'B', 'C', 'D', 'E', 'F'].flatMap((c, i) => [e('2026-08-05', 100, c), e('2026-09-05', 100, c), e('2026-10-05', 100, c), e('2026-11-05', 300 + i * 10, c)])
    expect(categoryMoves([...many, e('2026-11-05', 5000, null)], today)).toHaveLength(5)
  })
})

describe('unusualTransactions', () => {
  const amz = (d: string, a: number, name = 'AMAZON MKTP') => e(d, a, 'Shopping', name)
  const hist = [amz('2026-03-01', 50), amz('2026-04-01', 60), amz('2026-05-01', 70)] // median 60 -> threshold 120
  it('flags a charge at 2x the vendor median and at least $100; one below either bar is not', () => {
    expect(unusualTransactions([...hist, amz('2026-12-01', 120)], today)).toHaveLength(1)
    expect(unusualTransactions([...hist, amz('2026-12-01', 119)], today)).toHaveLength(0) // 1.98x
    const cheap = [amz('2026-03-01', 20), amz('2026-04-01', 20), amz('2026-05-01', 20)]
    expect(unusualTransactions([...cheap, amz('2026-12-01', 99)], today)).toHaveLength(0) // 5x but under $100
    expect(unusualTransactions([...cheap, amz('2026-12-01', 100)], today)).toHaveLength(1)
  })
  it('needs 3 earlier charges for the vendor', () => {
    expect(unusualTransactions([...hist.slice(0, 2), amz('2026-12-01', 500)], today)).toHaveLength(0)
    expect(unusualTransactions([...hist, amz('2026-12-01', 500)], today)).toHaveLength(1)
  })
  it('only looks at the last 35 days, and compares against charges before that window', () => {
    expect(unusualTransactions([...hist, amz('2026-11-05', 500)], today)).toHaveLength(1) // Dec 10 - 35 days = Nov 5
    expect(unusualTransactions([...hist, amz('2026-11-04', 500)], today)).toHaveLength(0)
    // an earlier big charge inside the window does not inflate the baseline
    expect(unusualTransactions([...hist, amz('2026-11-20', 400), amz('2026-12-01', 400)], today)).toHaveLength(2)
  })
  it('uses the median, not the mean', () => {
    const skew = [amz('2026-03-01', 10), amz('2026-04-01', 10), amz('2026-05-01', 400)] // mean 140, median 10
    expect(unusualTransactions([...skew, amz('2026-12-01', 150)], today)).toHaveLength(1)
  })
  it('groups by the first word, case-insensitively, and orders biggest first', () => {
    expect(vendorKey('Amazon.com*AB12')).toBe('AMAZON')
    const u = unusualTransactions([...hist, amz('2026-12-01', 130, 'amazon prime'), amz('2026-12-02', 300, 'Amazon.com*XY')], today)
    expect(u.map((x) => x.amount)).toEqual([300, 130])
  })
})
