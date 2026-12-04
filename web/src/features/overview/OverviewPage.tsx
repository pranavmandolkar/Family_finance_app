import { useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ComposedChart, Legend, Line, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Select } from '@/components/fields'
import { Kpi } from '@/components/Kpi'
import { formatMoney, formatWhole } from '@/lib/money'
import { Live, SourceNote, type Source } from '@/lib/api'
import { overview, type Expense, type OverviewInputs } from './compute'
import { DEMO_MONTH, demo } from './demo'

// Series colours are design tokens (index.css): every one is >= 3:1 on white. Lines also differ by dash pattern.
const C = { fixed: 'var(--color-warning)', variable: 'var(--color-negative)', income: 'var(--color-positive)', budget: 'var(--color-budget)', savings: 'var(--color-primary)' }
const MONTHS = Array.from({ length: 12 }, (_, i) => new Date(Date.UTC(2000, i, 1)).toLocaleDateString('en-US', { month: 'long', timeZone: 'UTC' }))
const compact = (n: number) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', notation: 'compact' }).format(n)
const money = (v: unknown) => formatMoney(Number(v))
const THIS_YEAR = new Date().getFullYear()
const YEARS = [THIS_YEAR - 2, THIS_YEAR - 1, THIS_YEAR, THIS_YEAR + 1] // same choices as the Streamlit selector
const pct = (n: number) => `${n.toFixed(1)}%`
const NOW = { year: THIS_YEAR, month: new Date().getMonth() + 1 } // the real app starts on the current month; demo data uses its own

export function OverviewView({ data, source, start }: { data: { inputs: OverviewInputs; expenses: Expense[] }; source: Source; start: { year: number; month: number } }) {
  const [year, setYear] = useState(start.year)
  const [month, setMonth] = useState(start.month)
  const r = useMemo(() => overview(data.inputs, data.expenses, year, month), [data, year, month])
  const m = r.metrics
  const slices = [
    { name: 'Fixed Expenses', value: r.ratio.fixed, color: C.fixed }, { name: 'Variable Expenses', value: r.ratio.variable, color: C.variable },
    { name: 'Savings', value: r.ratio.savings, color: C.savings },
  ]
  const last = r.months.at(-1)!
  const rows = r.categories.state === 'ok' ? r.categories.rows : []

  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-[28px] leading-[1.29] font-semibold">Financial Overview</h1>
        <SourceNote source={source} />
      </header>

      <div className="grid max-w-md grid-cols-2 gap-4">
        <Select label="Select Year" value={year} onChange={setYear} options={YEARS.map((y) => ({ value: y, label: String(y) }))} />
        <Select label="Select Month" value={month} onChange={setMonth} options={MONTHS.map((n, i) => ({ value: i + 1, label: n }))} />
      </div>

      <section aria-labelledby="kpi-h" className="space-y-3">
        <h2 id="kpi-h" className="text-xl font-semibold">{r.label}</h2>
        <div className="grid gap-4 md:grid-cols-3">
          <Kpi label="Monthly Income" value={formatMoney(m.income)} caption={`Based on ${m.activeSources} active income sources`} />
          <Kpi label="Fixed Expenses" value={formatMoney(m.fixed)} />
          <Kpi label="Variable Expenses" value={formatMoney(m.variable)} />
          {m.oneTime !== null ? <Kpi label="One time adjustments" value={formatMoney(m.oneTime)} /> : null}
          <Kpi label="Remaining Budget" value={formatMoney(m.remainingBudget)} tone={m.remainingBudget >= 0 ? 'positive' : 'negative'} note={m.remainingBudget >= 0 ? 'Under budget' : 'Over budget'} />
          <Kpi label="Remaining Income" value={formatMoney(m.remainingIncome)} tone={m.remainingIncome >= 0 ? 'positive' : 'negative'} note={m.remainingIncome >= 0 ? 'Surplus' : 'Shortfall'} />
        </div>
      </section>

      <section aria-labelledby="monthly-h" className="space-y-3">
        <h2 id="monthly-h" className="text-xl font-semibold">Monthly Financial Breakdown</h2>
        <div role="img" aria-label={`Twelve months ending ${r.label}. In ${last.label}: income ${formatWhole(last.income)}, fixed expenses ${formatWhole(last.fixed)}, variable expenses ${formatWhole(last.variable)}, savings ${formatWhole(last.savings)}. The table below lists every month.`} className="h-80">
          <ResponsiveContainer>
            <ComposedChart data={r.months} margin={{ left: 8, right: 16 }}>
              <CartesianGrid stroke="var(--color-border-soft)" strokeDasharray="3 3" />
              <XAxis dataKey="label" /><YAxis tickFormatter={compact} width={64} />
              <Tooltip formatter={money} /><Legend />
              <Bar dataKey="fixed" name="Fixed Expenses" stackId="e" fill={C.fixed} isAnimationActive={false} />
              <Bar dataKey="variable" name="Variable Expenses" stackId="e" fill={C.variable} isAnimationActive={false} />
              <Line dataKey="income" name="Income" stroke={C.income} strokeWidth={3} dot isAnimationActive={false} />
              <Line dataKey="budget" name="Budget" stroke={C.budget} strokeWidth={3} strokeDasharray="2 3" dot={false} isAnimationActive={false} />
              <Line dataKey="savings" name="Savings" stroke={C.savings} strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <details className="rounded-sm border border-border p-4">
          <summary className="min-h-11 cursor-pointer text-sm font-semibold">View the monthly data as a table</summary>
          <div className="overflow-x-auto">
            <table className="mt-2 w-full text-sm">
              <thead><tr className="border-b border-border text-left"><th className="py-2 font-semibold">Month</th>{['Income', 'Budget', 'Fixed', 'Variable', 'Savings'].map((h) => <th key={h} className="py-2 text-right font-semibold">{h}</th>)}</tr></thead>
              <tbody>{r.months.map((x) => (
                <tr key={x.label} className="border-b border-border-soft"><td className="py-2">{x.label}</td>{[x.income, x.budget, x.fixed, x.variable, x.savings].map((v, i) => <td key={i} className="tnum py-2 text-right">{formatMoney(v)}</td>)}</tr>
              ))}</tbody>
            </table>
          </div>
        </details>
      </section>

      <section aria-labelledby="ratio-h" className="space-y-3">
        <h2 id="ratio-h" className="text-xl font-semibold">Income vs Expense Ratio Analysis</h2>
        <div className="grid items-start gap-6 md:grid-cols-[2fr_1fr]">
          <div role="img" aria-label={`Donut chart: how income for ${r.label} splits into fixed expenses, variable expenses and savings. The table beside it lists the percentages.`} className="h-72">
            <ResponsiveContainer>
              <PieChart>
                <Pie data={slices.filter((s) => s.value > 0)} dataKey="value" nameKey="name" innerRadius="55%" outerRadius="85%" isAnimationActive={false}>
                  {slices.filter((s) => s.value > 0).map((s) => <Cell key={s.name} fill={s.color} />)}
                </Pie>
                <Tooltip formatter={(v) => pct(Number(v))} /><Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div>
            <table className="w-full text-sm">
              <thead><tr className="border-b border-border text-left"><th className="py-2 font-semibold">Share of income</th><th className="py-2 text-right font-semibold">%</th></tr></thead>
              <tbody>{slices.map((s) => (
                <tr key={s.name} className="border-b border-border-soft">
                  <td className="py-2"><span aria-hidden="true" className="mr-2 inline-block size-3 rounded-xs align-middle" style={{ background: s.color }} />{s.name}</td>
                  <td className="tnum py-2 text-right">{pct(s.value)}</td>
                </tr>
              ))}</tbody>
            </table>
            {m.income <= 0 ? <p className="mt-2 text-xs text-muted-foreground">No active income this month, so spending isn't shown as a share of income.</p> : null}
            {r.ratio.savings < 0 ? <p className="mt-2 text-xs text-muted-foreground">Spending is above income, so savings is negative and can't be drawn in the donut.</p> : null}
          </div>
        </div>
      </section>

      <section aria-labelledby="cat-h" className="space-y-3">
        <h2 id="cat-h" className="text-xl font-semibold">Expense Breakdown by Category</h2>
        {r.categories.state !== 'ok' ? <p role="status">{r.categories.message}</p> : (
          <>
            <div role="img" aria-label={`Budget versus actual expenses for each category in ${r.label}. The table below lists every value and the variance.`} style={{ height: Math.max(240, rows.length * 56) }}>
              <ResponsiveContainer>
                <BarChart data={rows} layout="vertical" margin={{ left: 16, right: 16 }}>
                  <CartesianGrid stroke="var(--color-border-soft)" strokeDasharray="3 3" />
                  <XAxis type="number" tickFormatter={compact} /><YAxis type="category" dataKey="category" width={120} />
                  <Tooltip formatter={money} /><Legend />
                  <Bar dataKey="budget" name="Budget" fill={C.savings} isAnimationActive={false} />
                  <Bar dataKey="expenses" name="Expenses" fill={C.variable} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <table className="w-full text-sm">
              <thead><tr className="border-b border-border text-left"><th className="py-2 font-semibold">Category</th>{['Budget', 'Expenses', 'Variance'].map((h) => <th key={h} className="py-2 text-right font-semibold">{h}</th>)}</tr></thead>
              <tbody>{rows.map((x) => (
                <tr key={x.category} className="border-b border-border-soft">
                  <td className="py-2">{x.category || '(No category)'}</td>
                  <td className="tnum py-2 text-right">{formatMoney(x.budget)}</td><td className="tnum py-2 text-right">{formatMoney(x.expenses)}</td>
                  <td className="tnum py-2 text-right">{formatMoney(x.variance)}<span className="ml-2 text-xs text-muted-foreground">{x.variance > 0 ? 'under' : x.variance < 0 ? 'over' : ''}</span></td>
                </tr>
              ))}</tbody>
            </table>
            <p className="text-xs text-muted-foreground">Variance = Budget − Expenses (positive means under budget)</p>
          </>
        )}
      </section>
    </div>
  )
}

export default function OverviewPage() {
  return <Live path="/api/overview" demo={demo}>{(d, s) => <OverviewView data={d} source={s} start={s === 'demo' ? DEMO_MONTH : NOW} />}</Live>
}
