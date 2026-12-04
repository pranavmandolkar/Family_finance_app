import { expect, test } from 'vitest'
import golden from '../../../../golden/expected.json'
import { trends } from './compute'

// Replays the Python app's recorded output (golden/expected.json) against the TypeScript port.
type Op = [string, unknown[], Record<string, unknown>]
const G = golden as unknown as Record<string, unknown>
const inputs = G.trends_inputs as Record<'multi' | 'edge', { Date: string; Amount: number }[]>
const ops = (section: string, name: string) => (G[section] as Op[]).filter((o) => o[0] === name)

const CASES: [string, { Date: string; Amount: number }[]][] = [
  ['trends_single_year', G.expenses_only as never], ['trends_multi_year', inputs.multi],
  ['trends_edge', inputs.edge], ['trends_empty', []],
]

test.each(CASES)('%s matches the golden output', (section, expenses) => {
  const r = trends(expenses)
  const [line, ...rest] = ops(section, 'px.line')
  const monthly = line[1][0] as { Month: string; Amount: number }[]
  expect(r.monthly.map((x) => x.month)).toEqual(monthly.map((x) => x.Month))
  r.monthly.forEach((x, i) => expect(x.amount).toBeCloseTo(monthly[i].Amount, 6))

  const hasYoy = ops(section, 'st.subheader').some((o) => o[1][0] === 'Year-over-Year Comparison')
  expect(r.yoy !== null).toBe(hasYoy)
  if (r.yoy) {
    const yoy = rest[0][1][0] as { Year: number; Month_Num: number; Amount: number }[]
    expect(r.yoy.map((x) => [x.year, x.month])).toEqual(yoy.map((x) => [x.Year, x.Month_Num]))
    r.yoy.forEach((x, i) => expect(x.amount).toBeCloseTo(yoy[i].Amount, 6))
  }

  const dow = ops(section, 'px.bar')[0][1][0] as { Day_of_Week: string; Amount: number | null }[]
  expect(r.dayOfWeek.map((x) => x.day)).toEqual(dow.map((x) => x.Day_of_Week))
  r.dayOfWeek.forEach((x, i) => (dow[i].Amount === null ? expect(x.amount).toBeNull() : expect(x.amount).toBeCloseTo(dow[i].Amount, 6)))
})
