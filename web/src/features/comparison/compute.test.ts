import { expect, test } from 'vitest'
import golden from '../../../../golden/expected.json'
import type { Txn } from '@/lib/types'
import { categoryOrder, categoryTrend, compare, comparisonMonths } from './compute'

// Replays the Python app's recorded output (golden/expected.json) against the TypeScript port.
type Op = [string, unknown[], Record<string, unknown>]
const G = golden as unknown as Record<string, unknown>
const inputs = G.comparison_inputs as Record<'hist' | 'edge', Omit<Txn, 'Sub_Category'>[]>
const asTxn = (rows: Omit<Txn, 'Sub_Category'>[]) => rows.map((r) => ({ ...r, Sub_Category: null })) as Txn[]
const hist = asTxn(inputs.hist), edge = asTxn(inputs.edge)
const section = (name: string) => G[`comparison_${name}`] as Op[]

// Python's formatting, so the golden strings can be compared as they are.
const usd = (n: number) => `$${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
const pctText = (n: number) => `${n >= 0 ? '+' : ''}${n.toFixed(1)}%`

type Case = { name: string; rows: Txn[]; months?: [string, string]; categories?: string[]; trend?: string }
const CASES: Case[] = [
  { name: 'jan_vs_feb', rows: hist },
  { name: 'dec_vs_jan', rows: hist, months: ['2025-12', '2026-01'] },
  { name: 'first3_categories', rows: hist, categories: categoryOrder(hist).slice(0, 3) },
  { name: 'shopping_trend', rows: hist, trend: 'Shopping' },
  { name: 'edge_mar_vs_apr', rows: edge, months: ['2026-03', '2026-04'] },
  { name: 'edge_default_months', rows: edge },
  { name: 'edge_subset', rows: edge, months: ['2026-03', '2026-04'], categories: ['Gas', 'Rent', 'Food'] },
  { name: 'edge_trend_gas', rows: edge, months: ['2026-03', '2026-04'], trend: 'Gas' },
]

test.each(CASES)('$name matches the golden output', ({ name, rows, months, categories, trend }) => {
  const ops = section(name)
  const all = comparisonMonths(rows)
  const [m1, m2] = months ?? [all.at(-2)!, all.at(-1)!]
  const r = compare(rows, m1, m2, categories)

  expect(ops.find((o) => o[0] === 'st.subheader')![1][0]).toBe(`Category Comparison: ${m1} vs ${m2}`)

  // table + bar chart: same rows in the same order
  const bars = ops.find((o) => o[0] === 'px.bar')![1][0] as Record<string, number | string>[]
  const shown = ops.find((o) => o[0] === 'st.dataframe')![1][0] as Record<string, string>[]
  expect(r.table.map((x) => x.category)).toEqual(bars.map((b) => b.Enhanced_Category))
  r.table.forEach((x, i) => {
    expect(shown[i]).toEqual({ [m1]: usd(x.m1), [m2]: usd(x.m2), Difference: usd(x.diff), '% Change': pctText(x.pct) })
    expect(x.diff).toBeCloseTo(bars[i].Difference as number, 6)
    expect(x.pct).toBeCloseTo(bars[i]['% Change'] as number, 6)
  })

  // "What caused the changes": every markdown line, in order
  const from = ops.findIndex((o) => o[1][0] === 'What Caused The Changes?')
  const to = ops.findIndex((o) => o[1][0] === 'Category Spending Trends')
  const expected = ops.slice(from + 1, to).map((o) => o[1][0])
  const lines: string[] = []
  const section_ = (title: string, movers: typeof r.increases, up: boolean) => {
    if (!movers.length) return
    lines.push(title)
    for (const m of movers) {
      lines.push(`#### ${m.category}: ${usd(up ? m.diff : -m.diff)} ${up ? 'increase' : 'decrease'} (${m.pct.toFixed(1)}%)`)
      if (m.merchants.length) {
        lines.push(`**Merchants with ${up ? 'increased' : 'decreased'} spending:**`)
        for (const x of m.merchants) lines.push(`- **${x.name}**: ${usd(x.m1)} → ${usd(x.m2)} (${up ? '+' : ''}${usd(x.diff)})`)
      }
      if (m.appeared.length) {
        lines.push(up ? '**New spending at:**' : '**No longer spending at:**')
        for (const [n, a] of m.appeared) lines.push(`- **${n}**: ${usd(a)}${up ? '' : ` in ${m1}`}`)
      }
      lines.push(`**Transaction frequency**: ${m.count1} → ${m.count2} transactions`)
    }
  }
  section_('### 📈 Notable Spending Increases', r.increases, true)
  section_('### 📉 Notable Spending Decreases', r.decreases, false)
  expect(lines).toEqual(expected)

  // trend: the chosen category (default = first), over all months
  const line = ops.find((o) => o[0] === 'px.line')!
  const chosen = trend ?? (categories ?? categoryOrder(rows))[0]
  expect(line[2].title).toBe(`Monthly Spending Trend: ${chosen}`)
  const points = categoryTrend(rows, chosen)
  const want = line[1][0] as { Month: string; Amount: number }[]
  expect(points.map((p) => p.month)).toEqual(want.map((w) => w.Month))
  points.forEach((p, i) => expect(p.amount).toBeCloseTo(want[i].Amount, 6))
})

test('one month of data: the app shows only a notice', () => {
  const ops = section('one_month_only')
  expect(ops.map((o) => o[0])).not.toContain('px.bar')
  expect(String(ops.at(-1)![1][0])).toMatch(/at least two months/)
  expect(comparisonMonths(hist.filter((r) => r.Date >= '2026-02-01')).length).toBeLessThan(2)
})
