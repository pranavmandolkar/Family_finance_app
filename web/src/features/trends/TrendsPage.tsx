import { CalendarClock, CalendarDays, Flame, TrendingUp } from 'lucide-react'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Kpi } from '@/components/Kpi'
import { pctChange, signedPct } from '@/lib/visuals'
import { formatMoney } from '@/lib/money'
import { cycleColors } from '@/lib/palette'
import { trends } from './compute'
import { demo } from './demo'
import { Live, SourceNote, type Source } from '@/lib/api'
import { Sortable, type Col } from '@/components/Sortable'

const DASHES = ['0', '6 4', '2 3', '8 3 2 3', '10 4'] // series must differ by more than hue (WCAG 1.4.1)
const compact = (n: number) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', notation: 'compact' }).format(n)
const money = (v: unknown) => formatMoney(Number(v))
const monthShort = (m: number) => new Date(Date.UTC(2000, m - 1, 1)).toLocaleDateString('en-US', { month: 'short', timeZone: 'UTC' })
const monthLabel = (m: string) => new Date(`${m}-01T00:00:00Z`).toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' })
const addMonth = (m: string) => { const [y, mo] = m.split('-').map(Number); return new Date(Date.UTC(y, mo, 1)).toISOString().slice(0, 7) }

export function TrendsView({ data, source }: { data: { Date: string; Amount: number }[]; source: Source }) {
  const r = trends(data)
  if (!r.monthly.length) return <p>No expenses yet. Upload transactions to see your spending trends.</p>

  // every month from first to last, so a month with no spending is a visible gap on the axis (the line still joins across it)
  const have = new Map(r.monthly.map((x) => [x.month, x.amount]))
  const months: string[] = []
  for (let m = r.monthly[0].month; m <= r.monthly.at(-1)!.month; m = addMonth(m)) months.push(m)
  const monthlyRows = months.map((month) => ({ month, amount: have.get(month) ?? null }))
  const skipped = months.length - r.monthly.length

  const years = r.yoy ? [...new Set(r.yoy.map((x) => String(x.year)))].sort() : []
  const yearColors = cycleColors(years)
  const yoyRows = Array.from({ length: 12 }, (_, i) => ({ month: i + 1, ...Object.fromEntries(years.map((y) => [y, r.yoy!.find((x) => String(x.year) === y && x.month === i + 1)?.amount ?? null])) }))
  const amounts = r.monthly.map((x) => x.amount)
  const average = amounts.reduce((t, a) => t + a, 0) / amounts.length
  const peak = r.monthly.reduce((p, x) => (x.amount > p.amount ? x : p))
  const change = amounts.length > 1 ? pctChange(amounts.at(-1)!, amounts.at(-2)!) : null
  const busiest = [...r.dayOfWeek].filter((d) => d.amount !== null).sort((a, b) => b.amount! - a.amount!)[0]

  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Spending Trends</h1>
        <p className="mt-1 text-muted-foreground">How spending moves over the months, the years and the week.</p>
        <SourceNote source={source} />
      </header>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Kpi icon={CalendarClock} label="Latest Month" value={formatMoney(amounts.at(-1)!)} caption={monthLabel(r.monthly.at(-1)!.month)} spark={amounts.length > 1 ? amounts : undefined}
          delta={change === null ? undefined : { text: `${signedPct(change)} vs ${monthLabel(r.monthly.at(-2)!.month)}`, good: change <= 0, up: change > 0 }} />
        <Kpi icon={CalendarDays} label="Average Month" value={formatMoney(average)} caption="Months with expenses only" />
        <Kpi icon={Flame} label="Highest Month" value={formatMoney(peak.amount)} caption={monthLabel(peak.month)} />
        {busiest ? <Kpi icon={TrendingUp} label="Busiest Day of the Week" value={busiest.day} caption={`${formatMoney(busiest.amount!)} in total`} /> : null}
      </div>

      <section aria-labelledby="monthly-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="monthly-h" className="text-xl font-semibold">Monthly Spending Trend</h2>
        <div role="img" aria-label={`Line chart of total expenses per month, ${monthLabel(months[0])} to ${monthLabel(months.at(-1)!)}. The table below lists every month.`} className="h-[400px]">
          <ResponsiveContainer>
            <AreaChart data={monthlyRows} margin={{ left: 8, right: 16 }}>
              <defs><linearGradient id="spend-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="var(--color-primary)" stopOpacity={0.25} /><stop offset="100%" stopColor="var(--color-primary)" stopOpacity={0} /></linearGradient></defs>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="month" tickFormatter={monthLabel} /><YAxis tickFormatter={compact} width={64} />
              <Tooltip labelFormatter={(m) => monthLabel(String(m))} formatter={money} />
              <ReferenceLine y={average} stroke="var(--color-muted-foreground)" strokeDasharray="4 4" label={{ value: `Average ${compact(average)}`, position: 'insideTopLeft', fill: 'var(--color-muted-foreground)', fontSize: 12 }} />
              <Area type="monotone" dataKey="amount" name="Total Expenses" stroke="var(--color-primary)" strokeWidth={2.5} fill="url(#spend-fill)" dot={{ r: 3, fill: 'var(--color-card)', strokeWidth: 2 }} connectNulls isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        {skipped > 0 ? <p className="text-sm text-muted-foreground">{skipped} month{skipped > 1 ? 's' : ''} with no expenses {skipped > 1 ? 'are' : 'is'} skipped: the line joins across {skipped > 1 ? 'them' : 'it'}, it does not drop to zero.</p> : null}
        <details className="rounded-xl border border-border px-4 py-1">
          <summary className="min-h-11 cursor-pointer text-sm font-semibold">View the monthly totals as a table</summary>
          <Sortable rows={r.monthly} cols={[['Month', (x) => x.month], ['Total Expenses', (x) => x.amount, 'text-right']]}>{(sorted, head) => (
            <table className="mt-2 w-full text-sm">
            <thead><tr className="border-b border-border text-left">{head}</tr></thead>
            <tbody>{sorted.map((x) => <tr key={x.month} className="border-b border-border-soft"><td className="py-2">{monthLabel(x.month)}</td><td className="tnum py-2 text-right">{formatMoney(x.amount)}</td></tr>)}</tbody>
          </table>
          )}</Sortable>
        </details>
      </section>

      {r.yoy ? (
        <section aria-labelledby="yoy-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
          <h2 id="yoy-h" className="text-xl font-semibold">Year-over-Year Comparison</h2>
          <div role="img" aria-label={`Line chart comparing monthly expenses across ${years.join(', ')}, January to December. The table below lists every value.`} className="h-[400px]">
            <ResponsiveContainer>
              <LineChart data={yoyRows} margin={{ left: 8, right: 16 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="month" ticks={Array.from({ length: 12 }, (_, i) => i + 1)} tickFormatter={monthShort} /><YAxis tickFormatter={compact} width={64} />
                <Tooltip labelFormatter={(m) => monthShort(Number(m))} formatter={money} /><Legend />
                {years.map((y, i) => <Line key={y} dataKey={y} name={y} stroke={yearColors[y]} strokeWidth={2} strokeDasharray={DASHES[i % DASHES.length]} dot connectNulls isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <details className="rounded-xl border border-border px-4 py-1">
            <summary className="min-h-11 cursor-pointer text-sm font-semibold">View the year-over-year data as a table</summary>
            <div className="overflow-x-auto">
              <Sortable rows={yoyRows} cols={[['Month', (x) => x.month], ...years.map((y): Col<(typeof yoyRows)[number]> => [y, (x) => (x as Record<string, number | null>)[y], 'text-right'])]}>{(sorted, head) => (
                <table className="mt-2 w-full text-sm">
                <thead><tr className="border-b border-border text-left">{head}</tr></thead>
                <tbody>{sorted.map((row) => (
                  <tr key={row.month} className="border-b border-border-soft"><td className="py-2">{monthShort(row.month)}</td>
                    {years.map((y) => { const v = (row as Record<string, number | null>)[y]; return <td key={y} className="tnum py-2 text-right">{v === null ? '—' : formatMoney(v)}</td> })}</tr>
                ))}</tbody>
              </table>
              )}</Sortable>
            </div>
          </details>
        </section>
      ) : null}

      <section aria-labelledby="dow-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="dow-h" className="text-xl font-semibold">Spending by Day of Week</h2>
        <div role="img" aria-label={`Bar chart of total spending for each day of the week.${busiest ? ` ${busiest.day} is highest at ${formatMoney(busiest.amount!)}.` : ''} The table below lists every day.`} className="h-[400px]">
          <ResponsiveContainer>
            <BarChart data={r.dayOfWeek} margin={{ left: 8, right: 16 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="day" /><YAxis tickFormatter={compact} width={64} />
              <Tooltip formatter={money} cursor={{ fill: 'var(--color-primary-soft)' }} />
              <Bar dataKey="amount" name="Total Spending" radius={[8, 8, 0, 0]} maxBarSize={64} isAnimationActive={false}>
                {r.dayOfWeek.map((d) => <Cell key={d.day} fill={busiest && d.day === busiest.day ? 'var(--color-primary-deep)' : 'var(--color-primary)'} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="text-sm text-muted-foreground">These are totals over the whole period, not averages: a weekday that occurs more often in the date range adds up higher.</p>
        <Sortable rows={r.dayOfWeek} cols={[['Day', (d) => r.dayOfWeek.indexOf(d)], ['Total Spending', (d) => d.amount, 'text-right']]}>{(sorted, head) => (
          <table className="w-full max-w-md text-sm">
          <thead><tr className="border-b border-border text-left">{head}</tr></thead>
          <tbody>{sorted.map((d) => <tr key={d.day} className="border-b border-border-soft"><td className="py-2">{d.day}</td><td className="tnum py-2 text-right">{d.amount === null ? '—' : formatMoney(d.amount)}</td></tr>)}</tbody>
        </table>
        )}</Sortable>
      </section>
    </div>
  )
}

export default function TrendsPage() {
  return <Live path="/api/transactions" demo={demo}>{(d, s) => <TrendsView data={d} source={s} />}</Live>
}
