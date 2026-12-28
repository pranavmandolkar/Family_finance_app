import { CalendarDays, Receipt, Wallet } from 'lucide-react'
import { useMemo } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { DateField } from '@/components/fields'
import { Kpi } from '@/components/Kpi'
import { formatMoney } from '@/lib/money'
import { RankBars } from '@/components/RankBars'
import { cycleColors } from '@/lib/palette'
import { usePersisted } from '@/lib/persist'
import { pctChange, signedPct, topShares } from '@/lib/visuals'
import { monthlySummary } from './compute'
import { demo } from './demo'
import { Live, SourceNote, type Source } from '@/lib/api'
import type { Expense } from '@/lib/types'
import { Sortable, type Col } from '@/components/Sortable'

const monthLabel = (m: string) => new Date(`${m}-01T00:00:00Z`).toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' })
const compact = (n: number) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', notation: 'compact' }).format(n)
const money = (v: unknown) => formatMoney(Number(v))

export function MonthlySummaryView({ data, source }: { data: Expense[]; source: Source }) {
  const dflt = useMemo(() => monthlySummary(data)!.range, [data])
  const [start, setStart] = usePersisted('monthly.start', dflt.start, (v) => typeof v === 'string') // the default follows the data; only a choice is kept
  const [end, setEnd] = usePersisted('monthly.end', dflt.end, (v) => typeof v === 'string')
  const r = useMemo(() => monthlySummary(data, start || undefined, end || undefined), [data, start, end])
  if (!r) return <p>No expenses yet. Upload transactions to see your monthly summary.</p>

  const colors = cycleColors(r.categories)
  const rows = r.months.map((month) => ({ month, ...Object.fromEntries(r.categories.map((c) => [c, r.bars.find((b) => b.month === month && b.category === c)?.amount ?? 0])) }))
  const charted = r.bars.reduce((s, b) => s + b.amount, 0)
  const uncharted = r.total - charted
  const monthTotals = rows.map((row) => r.categories.reduce((t, c) => t + ((row as Record<string, number | string>)[c] as number), 0))
  const last = monthTotals.at(-1), prev = monthTotals.at(-2)
  const change = last !== undefined && prev !== undefined ? pctChange(last, prev) : null
  const top = topShares(r.categories.map((c) => [c, r.bars.filter((b) => b.category === c).reduce((t, b) => t + b.amount, 0)]), 6)
  const summary = r.months.length
    ? `Expenses by category for ${r.months.length} month${r.months.length > 1 ? 's' : ''}, ${monthLabel(r.months[0])} to ${monthLabel(r.months.at(-1)!)}. The table below lists every value.`
    : 'No expenses in this date range.'

  return (
    <div className="space-y-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Monthly Expense Summary</h1>
          <p className="mt-1 text-muted-foreground">What you spent each month, and which categories drove it.</p>
          <SourceNote source={source} />
        </div>
        <div className="grid w-full max-w-sm grid-cols-2 gap-3 rounded-2xl border border-border bg-card p-3 shadow-card sm:w-auto">
          <DateField label="Start Date" value={start} onChange={setStart} />
          <DateField label="End Date" value={end} onChange={setEnd} />
        </div>
      </header>
      {start && end && start > end ? <p role="alert" className="text-sm font-semibold">The start date is after the end date, so there is nothing to show.</p> : null}

      <section aria-labelledby="stats-h" className="space-y-3">
        <h2 id="stats-h" className="sr-only">Summary statistics</h2>
        <div className="grid gap-4 md:grid-cols-3">
          <Kpi icon={Wallet} label="Total Expenses" value={formatMoney(r.total)} spark={monthTotals.length > 1 ? monthTotals : undefined}
            delta={change === null ? undefined : { text: `${signedPct(change)} latest month vs ${monthLabel(r.months.at(-2)!)}`, good: change <= 0, up: change > 0 }} />
          <Kpi icon={CalendarDays} label="Average Monthly Expense" value={r.average === null ? '—' : formatMoney(r.average)} caption="Months with expenses only" />
          <Kpi icon={Receipt} label="Number of Transactions" value={String(r.count)} />
        </div>
        {uncharted > 0.004 ? <p className="text-sm text-muted-foreground">Total Expenses includes {formatMoney(uncharted)} from transactions with no category, which the chart and table can't show.</p> : null}
      </section>

      <div className="grid items-start gap-6 xl:grid-cols-[2fr_1fr]">
      <section aria-labelledby="chart-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="chart-h" className="text-xl font-semibold">Monthly Expenses by Category</h2>
        {r.months.length === 0 ? <p role="status">No expenses in this date range.</p> : (
          <>
            <div role="img" aria-label={summary} className="h-[420px]">
              <ResponsiveContainer>
                <BarChart data={rows} margin={{ left: 8, right: 16 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="month" tickFormatter={monthLabel} /><YAxis tickFormatter={compact} width={64} />
                  <Tooltip labelFormatter={(m) => monthLabel(String(m))} formatter={money} cursor={{ fill: 'var(--color-primary-soft)' }} /><Legend />
                  {r.categories.map((c) => <Bar key={c} dataKey={c} stackId="m" fill={colors[c]} stroke="var(--color-card)" maxBarSize={56} isAnimationActive={false} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
            <details className="rounded-xl border border-border px-4 py-1">
              <summary className="min-h-11 cursor-pointer text-sm font-semibold">View the data as a table</summary>
              <div className="overflow-x-auto">
                <Sortable rows={rows} cols={[['Month', (x) => x.month], ...r.categories.map((c): Col<(typeof rows)[number]> => [c, (x) => (x as Record<string, number | string>)[c], 'text-right'])]}>{(sorted, head) => (
                  <table className="mt-2 w-full text-sm">
                  <thead><tr className="border-b border-border text-left">{head}</tr></thead>
                  <tbody>{sorted.map((row) => (
                    <tr key={row.month} className="border-b border-border-soft"><td className="py-2">{monthLabel(row.month)}</td>
                      {r.categories.map((c) => <td key={c} className="tnum py-2 text-right">{formatMoney((row as Record<string, number | string>)[c] as number)}</td>)}</tr>
                  ))}</tbody>
                </table>
                )}</Sortable>
              </div>
            </details>
          </>
        )}
      </section>
      {top.length ? (
        <section aria-labelledby="top-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
          <h2 id="top-h" className="text-xl font-semibold">Top Categories</h2>
          <p className="text-sm text-muted-foreground">Share of the categorized spending in this range.</p>
          <RankBars rows={top} colors={colors} />
        </section>
      ) : null}
      </div>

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
