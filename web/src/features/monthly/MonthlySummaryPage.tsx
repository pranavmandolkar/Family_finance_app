import { useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { DateField } from '@/components/fields'
import { Kpi } from '@/components/Kpi'
import { formatMoney } from '@/lib/money'
import { cycleColors } from '@/lib/palette'
import { monthlySummary } from './compute'
import { demo } from './demo'
import { Live, SourceNote, type Source } from '@/lib/api'
import type { Expense } from '@/lib/types'

const monthLabel = (m: string) => new Date(`${m}-01T00:00:00Z`).toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' })
const compact = (n: number) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', notation: 'compact' }).format(n)
const money = (v: unknown) => formatMoney(Number(v))

export function MonthlySummaryView({ data, source }: { data: Expense[]; source: Source }) {
  const dflt = useMemo(() => monthlySummary(data)!.range, [data])
  const [start, setStart] = useState(dflt.start)
  const [end, setEnd] = useState(dflt.end)
  const r = useMemo(() => monthlySummary(data, start || undefined, end || undefined), [data, start, end])
  if (!r) return <p>No expenses yet. Upload transactions to see your monthly summary.</p>

  const colors = cycleColors(r.categories)
  const rows = r.months.map((month) => ({ month, ...Object.fromEntries(r.categories.map((c) => [c, r.bars.find((b) => b.month === month && b.category === c)?.amount ?? 0])) }))
  const charted = r.bars.reduce((s, b) => s + b.amount, 0)
  const uncharted = r.total - charted
  const summary = r.months.length
    ? `Expenses by category for ${r.months.length} month${r.months.length > 1 ? 's' : ''}, ${monthLabel(r.months[0])} to ${monthLabel(r.months.at(-1)!)}. The table below lists every value.`
    : 'No expenses in this date range.'

  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-[28px] leading-[1.29] font-semibold">Monthly Expense Summary</h1>
        <SourceNote source={source} />
      </header>

      <div className="grid max-w-md grid-cols-2 gap-4">
        <DateField label="Start Date" value={start} onChange={setStart} />
        <DateField label="End Date" value={end} onChange={setEnd} />
      </div>
      {start && end && start > end ? <p role="alert" className="text-sm font-semibold">The start date is after the end date, so there is nothing to show.</p> : null}

      <section aria-labelledby="chart-h" className="space-y-3">
        <h2 id="chart-h" className="text-xl font-semibold">Monthly Expenses by Category</h2>
        {r.months.length === 0 ? <p role="status">No expenses in this date range.</p> : (
          <>
            <div role="img" aria-label={summary} className="h-[500px]">
              <ResponsiveContainer>
                <BarChart data={rows} margin={{ left: 8, right: 16 }}>
                  <CartesianGrid stroke="var(--color-border-soft)" strokeDasharray="3 3" />
                  <XAxis dataKey="month" tickFormatter={monthLabel} /><YAxis tickFormatter={compact} width={64} />
                  <Tooltip labelFormatter={(m) => monthLabel(String(m))} formatter={money} /><Legend />
                  {r.categories.map((c) => <Bar key={c} dataKey={c} stackId="m" fill={colors[c]} stroke="var(--color-background)" isAnimationActive={false} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
            <details className="rounded-sm border border-border p-4">
              <summary className="min-h-11 cursor-pointer text-sm font-semibold">View the data as a table</summary>
              <div className="overflow-x-auto">
                <table className="mt-2 w-full text-sm">
                  <thead><tr className="border-b border-border text-left"><th className="py-2 font-semibold">Month</th>{r.categories.map((c) => <th key={c} className="py-2 text-right font-semibold">{c}</th>)}</tr></thead>
                  <tbody>{rows.map((row) => (
                    <tr key={row.month} className="border-b border-border-soft"><td className="py-2">{monthLabel(row.month)}</td>
                      {r.categories.map((c) => <td key={c} className="tnum py-2 text-right">{formatMoney((row as Record<string, number | string>)[c] as number)}</td>)}</tr>
                  ))}</tbody>
                </table>
              </div>
            </details>
          </>
        )}
      </section>

      <section aria-labelledby="stats-h" className="space-y-3">
        <h2 id="stats-h" className="sr-only">Summary statistics</h2>
        <div className="grid gap-4 md:grid-cols-3">
          <Kpi label="Total Expenses" value={formatMoney(r.total)} />
          <Kpi label="Average Monthly Expense" value={r.average === null ? '—' : formatMoney(r.average)} caption="Months with expenses only" />
          <Kpi label="Number of Transactions" value={String(r.count)} />
        </div>
        {uncharted > 0.004 ? <p className="text-sm text-muted-foreground">Total Expenses includes {formatMoney(uncharted)} from transactions with no category, which the chart and table can't show.</p> : null}
      </section>
    </div>
  )
}

export default function MonthlySummaryPage() {
  return (
    <Live path="/api/transactions" demo={demo} isEmpty={(d) => !d.length} empty="No expenses yet. Import transactions to see your monthly summary.">
      {(d, s) => <MonthlySummaryView data={d} source={s} />}
    </Live>
  )
}
