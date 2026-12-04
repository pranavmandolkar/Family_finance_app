import { useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Segmented } from '@/components/fields'
import { Kpi } from '@/components/Kpi'
import { formatWhole } from '@/lib/money'
import { netWorth, TOTAL_COLOR, type Account, type Balance, type Freq } from './compute'
import { demo } from './demo'
import { Live, SourceNote, type Source } from '@/lib/api'

type Dim = 'bank' | 'type' | 'owner'
const DIMS: { value: Dim; label: string }[] = [
  { value: 'bank', label: 'By Bank' }, { value: 'type', label: 'By Account Type' }, { value: 'owner', label: 'By Owner' },
]
const DASHES = ['0', '6 4', '2 3', '8 3 2 3', '10 4'] // hue alone must not identify a series (WCAG 1.4.1)

const periodLabel = (p: string, freq: Freq) =>
  new Date(`${p}T00:00:00Z`).toLocaleDateString('en-US', freq === 'Yearly' ? { year: 'numeric', timeZone: 'UTC' } : { month: 'short', year: 'numeric', timeZone: 'UTC' })
const compact = (n: number) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', notation: 'compact' }).format(n)

export function NetWorthView({ data, source }: { data: { accounts: Account[]; balances: Balance[] }; source: Source }) {
  const [dim, setDim] = useState<Dim>('bank')
  const [freq, setFreq] = useState<Freq>('Monthly')
  const r = useMemo(() => netWorth(data.accounts, data.balances, freq), [data, freq])

  if (!r) return <p>Add accounts and balances to see your net worth over time.</p>

  const slices = r.breakdown[dim]
  const colors = r.colors[dim]
  const dimLabel = { bank: 'Bank', type: 'Account Type', owner: 'Owner' }[dim]
  const hasNegative = slices.some((s) => s.balance < 0)

  const series = Object.keys(r.colors.trendOwner).sort((a, b) => (a === 'Total' ? -1 : b === 'Total' ? 1 : a < b ? -1 : 1))
  const periods = [...new Set(r.trend.map((p) => p.period))]
  const trendRows = periods.map((period) => ({ period, ...Object.fromEntries(r.trend.filter((p) => p.period === period).map((p) => [p.owner, p.balance])) }))
  const types = Object.keys(r.colors.trendType)
  const typeRows = periods.map((period) => ({ period, ...Object.fromEntries(r.byType.filter((p) => p.period === period).map((p) => [p.account_type, p.balance])) }))
  const totals = r.trend.filter((p) => p.owner === 'Total')
  const summary = `Total net worth went from ${formatWhole(totals[0].balance)} in ${periodLabel(totals[0].period, freq)} to ${formatWhole(totals.at(-1)!.balance)} in ${periodLabel(totals.at(-1)!.period, freq)}.`

  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-[28px] leading-[1.29] font-semibold">Net Worth</h1>
        <SourceNote source={source} />
      </header>

      <section aria-labelledby="total-h" className="space-y-3">
        <h2 id="total-h" className="text-xl font-semibold">Total Net Worth</h2>
        <div className="grid gap-4 md:grid-cols-3">
          <Kpi label="Total Net Worth" value={formatWhole(r.kpis.total)} />
          <Kpi label="Investments & Savings" value={formatWhole(r.kpis.invest)} caption={r.kpis.investCaption} />
          <Kpi label="Retirement (401k / Roth)" value={formatWhole(r.kpis.retirement)} caption={r.kpis.retirementCaption} />
        </div>
      </section>

      <section aria-labelledby="breakdown-h" className="space-y-3">
        <h2 id="breakdown-h" className="text-xl font-semibold">Breakdown</h2>
        <Segmented legend="Breakdown by" value={dim} options={DIMS} onChange={setDim} />
        <div className="grid items-start gap-6 md:grid-cols-[2fr_1fr]">
          <div role="img" aria-label={`Donut chart of the latest balance ${DIMS.find((d) => d.value === dim)!.label.toLowerCase()}. The table beside it lists every value.`} className="h-72">
            <ResponsiveContainer>
              <PieChart>
                <Pie data={slices.filter((s) => s.balance > 0)} dataKey="balance" nameKey="name" innerRadius="55%" outerRadius="85%" isAnimationActive={false}>
                  {slices.filter((s) => s.balance > 0).map((s) => <Cell key={s.name} fill={colors[s.name]} />)}
                </Pie>
                <Tooltip formatter={(v) => formatWhole(Number(v))} />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div>
            <table className="w-full text-sm">
              <thead><tr className="border-b border-border text-left"><th className="py-2 font-semibold">{dimLabel}</th><th className="py-2 text-right font-semibold">Balance</th></tr></thead>
              <tbody>
                {slices.map((s) => (
                  <tr key={s.name} className="border-b border-border-soft">
                    <td className="py-2"><span aria-hidden="true" className="mr-2 inline-block size-3 rounded-xs align-middle" style={{ background: colors[s.name] }} />{s.name}</td>
                    <td className="tnum py-2 text-right">{formatWhole(s.balance)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {hasNegative ? <p className="mt-2 text-xs text-muted-foreground">Negative balances (debts) are listed here but can't be drawn in the donut.</p> : null}
          </div>
        </div>
      </section>

      <section aria-labelledby="trend-h" className="space-y-3">
        <h2 id="trend-h" className="text-xl font-semibold">Trend</h2>
        <Segmented legend="Trend view" value={freq} options={[{ value: 'Monthly', label: 'Monthly' }, { value: 'Yearly', label: 'Yearly' }]} onChange={setFreq} />
        <p className="text-sm text-muted-foreground">{summary}</p>

        <h3 className="text-base font-semibold">Net Worth Over Time ({freq})</h3>
        <div role="img" aria-label={`Line chart. ${summary}`} className="h-80">
          <ResponsiveContainer>
            <LineChart data={trendRows} margin={{ left: 8, right: 16 }}>
              <CartesianGrid stroke="var(--color-border-soft)" strokeDasharray="3 3" />
              <XAxis dataKey="period" tickFormatter={(p) => periodLabel(p, freq)} />
              <YAxis tickFormatter={compact} width={64} />
              <Tooltip labelFormatter={(p) => periodLabel(String(p), freq)} formatter={(v) => formatWhole(Number(v))} />
              <Legend />
              {series.map((s, i) => (
                <Line key={s} type="monotone" dataKey={s} stroke={s === 'Total' ? TOTAL_COLOR : r.colors.trendOwner[s]}
                  strokeWidth={s === 'Total' ? 4 : 2} strokeDasharray={s === 'Total' ? '0' : DASHES[i % DASHES.length]} dot isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>

        <h3 className="text-base font-semibold">Net Worth by Account Type ({freq})</h3>
        <div role="img" aria-label="Stacked bar chart of net worth by account type over time. The data table below lists every value." className="h-80">
          <ResponsiveContainer>
            <BarChart data={typeRows} margin={{ left: 8, right: 16 }}>
              <CartesianGrid stroke="var(--color-border-soft)" strokeDasharray="3 3" />
              <XAxis dataKey="period" tickFormatter={(p) => periodLabel(p, freq)} />
              <YAxis tickFormatter={compact} width={64} />
              <Tooltip labelFormatter={(p) => periodLabel(String(p), freq)} formatter={(v) => formatWhole(Number(v))} />
              <Legend />
              {types.map((t) => <Bar key={t} dataKey={t} stackId="a" fill={r.colors.trendType[t]} isAnimationActive={false} />)}
            </BarChart>
          </ResponsiveContainer>
        </div>

        <details className="rounded-sm border border-border p-4">
          <summary className="min-h-11 cursor-pointer text-sm font-semibold">View the trend data as a table</summary>
          <div className="overflow-x-auto">
            <table className="mt-2 w-full text-sm">
              <thead><tr className="border-b border-border text-left"><th className="py-2 font-semibold">Period</th>{series.map((s) => <th key={s} className="py-2 text-right font-semibold">{s}</th>)}</tr></thead>
              <tbody>
                {trendRows.map((row) => (
                  <tr key={row.period} className="border-b border-border-soft">
                    <td className="py-2">{periodLabel(row.period, freq)}</td>
                    {series.map((s) => <td key={s} className="tnum py-2 text-right">{(row as Record<string, number | string>)[s] === undefined ? '—' : formatWhole(Number((row as Record<string, number | string>)[s]))}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>
    </div>
  )
}

export default function NetWorthPage() {
  return <Live path="/api/net-worth" demo={demo}>{(d, s) => <NetWorthView data={d} source={s} />}</Live>
}
