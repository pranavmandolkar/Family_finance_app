import { useMemo } from 'react'
import { Bar, CartesianGrid, Cell, ComposedChart, Legend, Line, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ArrowDownRight, ArrowUpRight, Banknote, Coins, Home, PiggyBank, Scale, ShoppingCart } from 'lucide-react'
import { Select } from '@/components/fields'
import { outsideLabel } from '@/components/pieLabels'
import { PALETTE } from '@/lib/palette'
import { usePersisted, writePersisted } from '@/lib/persist'
import { Kpi } from '@/components/Kpi'
import { formatMoney, formatWhole } from '@/lib/money'
import { Live, SourceNote, type Source } from '@/lib/api'
import { overview, type Expense, type OverviewInputs } from './compute'
import { projection, type Today } from './projection'
import { categoryMoves, unusualTransactions } from './changes'
import { DEMO_MONTH, demo } from './demo'
import { Sortable } from '@/components/Sortable'

// Series colours come from the validated palette (every one >= 3:1 on white). Lines also differ by dash pattern.
const C = { fixed: PALETTE[1]!, variable: PALETTE[3]!, income: PALETTE[2]!, budget: PALETTE[6]!, savings: PALETTE[0]! } // palette slots, validated in lib/palette.ts
const MONTHS = Array.from({ length: 12 }, (_, i) => new Date(Date.UTC(2000, i, 1)).toLocaleDateString('en-US', { month: 'long', timeZone: 'UTC' }))
const compact = (n: number) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', notation: 'compact' }).format(n)
const money = (v: unknown) => formatMoney(Number(v))
const THIS_YEAR = new Date().getFullYear()
const YEARS = [THIS_YEAR - 2, THIS_YEAR - 1, THIS_YEAR, THIS_YEAR + 1] // same choices as the Streamlit selector
const pct = (n: number) => `${n.toFixed(1)}%`
const NOW = { year: THIS_YEAR, month: new Date().getMonth() + 1 } // the real app starts on the current month; demo data uses its own

const localToday = (): Today => { const d = new Date(); return { year: d.getFullYear(), month: d.getMonth() + 1, day: d.getDate() } }

export function OverviewView({ data, source, start, today = localToday() }: { data: { inputs: OverviewInputs; expenses: Expense[] }; source: Source; start: { year: number; month: number }; today?: Today }) {
  const [year, setYear] = usePersisted('overview.year', start.year, (y) => YEARS.includes(y)) // a choice survives leaving the page
  const [month, setMonth] = usePersisted('overview.month', start.month, (m) => Number.isInteger(m) && m >= 1 && m <= 12)
  const r = useMemo(() => overview(data.inputs, data.expenses, year, month), [data, year, month])
  const m = r.metrics
  const moves = useMemo(() => categoryMoves(data.expenses, today), [data, today.year, today.month, today.day]) // eslint-disable-line react-hooks/exhaustive-deps
  const unusual = useMemo(() => unusualTransactions(data.expenses, today), [data, today.year, today.month, today.day]) // eslint-disable-line react-hooks/exhaustive-deps
  const proj = useMemo(() => projection(data.inputs, data.expenses, year, month, today), [data, year, month, today.year, today.month, today.day]) // eslint-disable-line react-hooks/exhaustive-deps
  const slices = [
    { name: 'Fixed Expenses', value: r.ratio.fixed, color: C.fixed }, { name: 'Variable Expenses', value: r.ratio.variable, color: C.variable },
    { name: 'Savings', value: r.ratio.savings, color: C.savings },
  ]
  const last = r.months.at(-1)!
  const rows = r.categories.state === 'ok' ? r.categories.rows : []

  return (
    <div className="space-y-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Financial Overview</h1>
          <p className="mt-1 text-muted-foreground">Income, spending and budget for the month, and how the last twelve compare.</p>
          <SourceNote source={source} />
        </div>
        <div className="grid w-full max-w-sm grid-cols-2 gap-3 rounded-2xl border border-border bg-card p-3 shadow-card sm:w-auto">
          <Select label="Select Year" value={year} onChange={setYear} options={YEARS.map((y) => ({ value: y, label: String(y) }))} />
          <Select label="Select Month" value={month} onChange={setMonth} options={MONTHS.map((n, i) => ({ value: i + 1, label: n }))} />
        </div>
      </header>

      <section aria-labelledby="kpi-h" className="space-y-4">
        <h2 id="kpi-h" className="text-xl font-semibold tracking-tight">{r.label}</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <Kpi icon={Banknote} label="Monthly Income" value={formatMoney(m.income)} caption={m.fromDeposits.length ? `Bank deposits: ${m.fromDeposits.join(', ')}${m.activeSources ? `; plus ${m.activeSources} manual` : ''}` : `Based on ${m.activeSources} active income sources`} />
          <Kpi icon={Home} label="Fixed Expenses" value={formatMoney(m.fixed)} />
          <Kpi icon={ShoppingCart} label="Variable Expenses" value={formatMoney(m.variable)} />
          {m.oneTime !== null ? <Kpi icon={Scale} label="One time adjustments" value={formatMoney(m.oneTime)} /> : null}
          <Kpi icon={PiggyBank} label="Remaining Budget" value={formatMoney(m.remainingBudget)} tone={m.remainingBudget >= 0 ? 'positive' : 'negative'} note={m.remainingBudget >= 0 ? 'Under budget' : 'Over budget'} />
          <Kpi icon={Coins} label="Remaining Income" value={formatMoney(m.remainingIncome)} tone={m.remainingIncome >= 0 ? 'positive' : 'negative'} note={m.remainingIncome >= 0 ? 'Surplus' : 'Shortfall'} />
        </div>
      </section>

      {proj ? (
        <section aria-labelledby="proj-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
          <div>
            <h2 id="proj-h" className="text-xl font-semibold">Where this month will land</h2>
            <p className="mt-1 text-sm text-muted-foreground">Fixed payments count once; variable spending is extended at the pace so far ({today.day} of {new Date(Date.UTC(year, month, 0)).getUTCDate()} days).</p>
          </div>
          <div className="grid gap-4 sm:grid-cols-3">
            <Kpi icon={ShoppingCart} label="Variable spent so far" value={formatMoney(proj.variableSoFar)} />
            <Kpi icon={ShoppingCart} label="Projected variable" value={formatMoney(proj.variableProjected)} />
            <Kpi icon={PiggyBank} label="Projected Remaining Budget" value={formatMoney(proj.remaining)} tone={proj.remaining >= 0 ? 'positive' : 'negative'} note={proj.remaining >= 0 ? 'On track for under budget' : 'On track to go over budget'} />
          </div>
          {proj.rows.some((x) => x.over > 0) ? (
            <Sortable rows={proj.rows.filter((x) => x.over > 0)} th="py-1" cols={[['Category', (x) => x.category], ['Budget', (x) => x.budget, 'text-right'], ['Projected', (x) => x.projected, 'text-right'], ['Over by', (x) => x.over, 'text-right']]}>{(sorted, head) => (
              <table className="w-full text-sm">
              <caption className="pb-2 text-left font-semibold">Categories projected over budget</caption>
              <thead><tr className="text-left text-muted-foreground">{head}</tr></thead>
              <tbody>{sorted.map((x) => (
                <tr key={x.category} className="border-t border-border-soft"><th scope="row" className="py-1.5 text-left font-medium">{x.category}</th><td className="tnum py-1.5 text-right">{formatMoney(x.budget)}</td><td className="tnum py-1.5 text-right">{formatMoney(x.projected)}</td><td className="tnum py-1.5 text-right font-semibold text-negative">{formatMoney(x.over)}</td></tr>
              ))}</tbody>
            </table>
            )}</Sortable>
          ) : proj.rows.length ? <p className="text-sm font-semibold text-positive">Every budgeted category is on track.</p> : null}
          {proj.rows.some((x) => x.over <= 0) ? <p className="text-sm text-muted-foreground">{proj.rows.filter((x) => x.over <= 0).length} budgeted {proj.rows.filter((x) => x.over <= 0).length === 1 ? 'category' : 'categories'} on track.</p> : null}
        </section>
      ) : null}

      {source === 'live' ? (
        <section aria-labelledby="chg-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
          <div>
            <h2 id="chg-h" className="text-xl font-semibold">What changed</h2>
            <p className="mt-1 text-sm text-muted-foreground">Last month against your average of the three months before, and recent charges that are large for their vendor.</p>
          </div>
          <div className="grid gap-6 md:grid-cols-2">
            <div>
              <h3 className="text-sm font-semibold">Categories that moved</h3>
              {moves.length ? (
                <ul className="mt-2 space-y-2 text-sm">
                  {moves.map((x) => (
                    <li key={x.category} className="flex items-start gap-2">
                      {x.delta > 0 ? <ArrowUpRight aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-warning" /> : <ArrowDownRight aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-positive" />}
                      <span><b>{x.category}</b> {x.delta > 0 ? 'up' : 'down'} {formatMoney(Math.abs(x.delta))}{x.pct === null ? ' (new: nothing in the three months before)' : `, ${x.pct > 0 ? '+' : '-'}${Math.abs(x.pct).toFixed(0)}% vs your 3-month average`} <span className="text-muted-foreground">({formatMoney(x.last)} vs {formatMoney(x.avg)})</span></span>
                    </li>
                  ))}
                </ul>
              ) : <p className="mt-2 text-sm text-muted-foreground">No category moved much.</p>}
            </div>
            <div>
              <h3 className="text-sm font-semibold">Unusual charges (last 35 days)</h3>
              {unusual.length ? (
                <ul className="mt-2 space-y-2 text-sm">
                  {unusual.map((x, i) => (
                    <li key={`${x.date}-${i}`}>
                      <b className="tnum">{formatMoney(x.amount)}</b> {x.description} <span className="text-muted-foreground">on {x.date}, usually {formatMoney(x.typical)}</span>{' '}
                      <a href="/transactions" className="font-semibold underline" onClick={() => { writePersisted('tx.tab', 'details'); writePersisted('tx.search', x.vendor) }}>See {x.vendor.toLowerCase()} charges</a>
                    </li>
                  ))}
                </ul>
              ) : <p className="mt-2 text-sm text-muted-foreground">Nothing unusual.</p>}
            </div>
          </div>
        </section>
      ) : null}

      <section aria-labelledby="monthly-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="monthly-h" className="text-xl font-semibold">Monthly Financial Breakdown</h2>
        <div role="img" aria-label={`Twelve months ending ${r.label}. In ${last.label}: income ${formatWhole(last.income)}, fixed expenses ${formatWhole(last.fixed)}, variable expenses ${formatWhole(last.variable)}, savings ${formatWhole(last.savings)}. The table below lists every month.`} className="h-80">
          <ResponsiveContainer>
            <ComposedChart data={r.months} margin={{ left: 8, right: 16 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="label" /><YAxis tickFormatter={compact} width={64} />
              <Tooltip formatter={money} cursor={{ fill: 'var(--color-primary-soft)' }} /><Legend />
              <Bar dataKey="fixed" name="Fixed Expenses" stackId="e" fill={C.fixed} maxBarSize={44} isAnimationActive={false} />
              <Bar dataKey="variable" name="Variable Expenses" stackId="e" fill={C.variable} radius={[6, 6, 0, 0]} maxBarSize={44} isAnimationActive={false} />
              <Line dataKey="income" name="Income" stroke={C.income} strokeWidth={3} dot isAnimationActive={false} />
              <Line dataKey="budget" name="Budget" stroke={C.budget} strokeWidth={3} strokeDasharray="2 3" dot={false} isAnimationActive={false} />
              <Line dataKey="savings" name="Savings" stroke={C.savings} strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <details className="rounded-xl border border-border px-4 py-1">
          <summary className="min-h-11 cursor-pointer text-sm font-semibold">View the monthly data as a table</summary>
          <div className="overflow-x-auto">
            <Sortable rows={r.months} cols={[['Month', (x) => r.months.indexOf(x)], ['Income', (x) => x.income, 'text-right'], ['Budget', (x) => x.budget, 'text-right'], ['Fixed', (x) => x.fixed, 'text-right'], ['Variable', (x) => x.variable, 'text-right'], ['Savings', (x) => x.savings, 'text-right']]}>{(sorted, head) => (
              <table className="mt-2 w-full text-sm">
              <thead><tr className="border-b border-border text-left">{head}</tr></thead>
              <tbody>{sorted.map((x) => (
                <tr key={x.label} className="border-b border-border-soft"><td className="py-2">{x.label}</td>{[x.income, x.budget, x.fixed, x.variable, x.savings].map((v, i) => <td key={i} className="tnum py-2 text-right">{formatMoney(v)}</td>)}</tr>
              ))}</tbody>
            </table>
            )}</Sortable>
          </div>
        </details>
      </section>

      <section aria-labelledby="ratio-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="ratio-h" className="text-xl font-semibold">Income vs Expense Ratio Analysis</h2>
        <div className="grid items-start gap-6 md:grid-cols-[2fr_1fr]">
          <div role="img" aria-label={`Donut chart: how income for ${r.label} splits into fixed expenses, variable expenses and savings. The table beside it lists the percentages.`} className="h-72">
            <ResponsiveContainer>
              <PieChart>
                <Pie data={slices.filter((s) => s.value > 0)} dataKey="value" nameKey="name" innerRadius="48%" outerRadius="74%" label={outsideLabel} isAnimationActive={false}>
                  {slices.filter((s) => s.value > 0).map((s) => <Cell key={s.name} fill={s.color} />)}
                </Pie>
                <Tooltip formatter={(v) => `${formatMoney((Number(v) / 100) * m.income)} (${pct(Number(v))})`} /><Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div>
            <Sortable rows={slices} cols={[['Share of income', (s) => s.name], ['%', (s) => s.value, 'text-right']]}>{(sorted, head) => (
              <table className="w-full text-sm">
              <thead><tr className="border-b border-border text-left">{head}</tr></thead>
              <tbody>{sorted.map((s) => (
                <tr key={s.name} className="border-b border-border-soft">
                  <td className="py-2"><span aria-hidden="true" className="mr-2 inline-block size-3 rounded-xs align-middle" style={{ background: s.color }} />{s.name}</td>
                  <td className="tnum py-2 text-right">{pct(s.value)}</td>
                </tr>
              ))}</tbody>
            </table>
            )}</Sortable>
            {m.income <= 0 ? <p className="mt-2 text-xs text-muted-foreground">No active income this month, so spending isn't shown as a share of income.</p> : null}
            {r.ratio.savings < 0 ? <p className="mt-2 text-xs text-muted-foreground">Spending is above income, so savings is negative and can't be drawn in the donut.</p> : null}
          </div>
        </div>
      </section>

      <section aria-labelledby="cat-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="cat-h" className="text-xl font-semibold">Expense Breakdown by Category</h2>
        {r.categories.state !== 'ok' ? <p role="status">{r.categories.message}</p> : (
          <>
            <ul className="grid gap-x-8 gap-y-5 md:grid-cols-2">
              {rows.map((x) => {
                const used = x.budget > 0 ? x.expenses / x.budget : null
                const over = x.variance < 0
                const bar = over ? 'bg-negative' : used !== null && used > 0.85 ? 'bg-warning' : 'bg-primary'
                return (
                  <li key={x.category}>
                    <div className="flex items-baseline justify-between gap-3 text-sm">
                      <span className="font-semibold">{x.category || '(No category)'}</span>
                      <span className="tnum text-muted-foreground">{formatMoney(x.expenses)} of {formatMoney(x.budget)}</span>
                    </div>
                    <div aria-hidden="true" className="mt-2 h-2.5 overflow-hidden rounded-full bg-border-soft">
                      <div className={`h-full rounded-full ${bar}`} style={{ width: `${Math.min(100, (used ?? (x.expenses > 0 ? 1 : 0)) * 100)}%` }} />
                    </div>
                    <p className={`mt-1 text-xs font-medium ${over ? 'text-negative' : 'text-muted-foreground'}`}>
                      {over ? `Over budget by ${formatMoney(-x.variance)}` : used === null ? 'No budget set' : `${Math.round(used * 100)}% used, ${formatMoney(x.variance)} left`}
                    </p>
                  </li>
                )
              })}
            </ul>
            <details className="rounded-xl border border-border px-4 py-1">
              <summary className="min-h-11 cursor-pointer text-sm font-semibold">View budget versus expenses as a table</summary>
            <Sortable rows={rows} cols={[['Category', (x) => x.category], ['Budget', (x) => x.budget, 'text-right'], ['Expenses', (x) => x.expenses, 'text-right'], ['Variance', (x) => x.variance, 'text-right']]}>{(sorted, head) => (
              <table className="w-full text-sm">
              <thead><tr className="border-b border-border text-left">{head}</tr></thead>
              <tbody>{sorted.map((x) => (
                <tr key={x.category} className="border-b border-border-soft">
                  <td className="py-2">{x.category || '(No category)'}</td>
                  <td className="tnum py-2 text-right">{formatMoney(x.budget)}</td><td className="tnum py-2 text-right">{formatMoney(x.expenses)}</td>
                  <td className="tnum py-2 text-right">{formatMoney(x.variance)}<span className="ml-2 text-xs text-muted-foreground">{x.variance > 0 ? 'under' : x.variance < 0 ? 'over' : ''}</span></td>
                </tr>
              ))}</tbody>
            </table>
            )}</Sortable>
            </details>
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
