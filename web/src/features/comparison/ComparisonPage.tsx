import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Select } from '@/components/fields'
import { formatMoney } from '@/lib/money'
import { categoryOrder, categoryTrend, compare, comparisonMonths, type Mover } from './compute'
import { demo } from './demo'
import { Live, SourceNote, type Source } from '@/lib/api'
import { usePersisted } from '@/lib/persist'
import type { Txn } from '@/lib/types'
import { Sortable } from '@/components/Sortable'

const compact = (n: number) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', notation: 'compact' }).format(n)
const money = (v: unknown) => formatMoney(Number(v))
const signed = (n: number) => `${n > 0 ? '+' : ''}${formatMoney(n)}` // the sign is the cue, so it is never colour alone
const pct = (n: number) => `${n >= 0 ? '+' : ''}${n.toFixed(1)}%`
const monthLabel = (m: string) => new Date(`${m}-01T00:00:00Z`).toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' })

function Movers({ title, movers, up, m1 }: { title: string; movers: Mover[]; up: boolean; m1: string }) {
  if (!movers.length) return null
  return (
    <section className="space-y-4">
      <h3 className="text-lg font-semibold">{title}</h3>
      {movers.map((m) => (
        <article key={m.category} className="rounded-xl border border-border-soft bg-background p-5">
          <h4 className="font-semibold">{m.category}: {formatMoney(Math.abs(m.diff))} {up ? 'increase' : 'decrease'} ({m.pct.toFixed(1)}%)</h4>
          {m.merchants.length ? (
            <>
              <p className="mt-3 text-sm font-semibold">Merchants with {up ? 'increased' : 'decreased'} spending</p>
              <ul className="list-disc pl-6 text-sm">
                {m.merchants.map((x) => <li key={x.name}><b>{x.name}</b>: {formatMoney(x.m1)} → {formatMoney(x.m2)} ({signed(x.diff)})</li>)}
              </ul>
            </>
          ) : null}
          {m.appeared.length ? (
            <>
              <p className="mt-3 text-sm font-semibold">{up ? 'New spending at' : 'No longer spending at'}</p>
              <ul className="list-disc pl-6 text-sm">
                {m.appeared.map(([name, amount]) => <li key={name}><b>{name}</b>: {formatMoney(amount)}{up ? '' : ` in ${m1}`}</li>)}
              </ul>
            </>
          ) : null}
          <p className="mt-3 text-sm text-muted-foreground">Transaction frequency: {m.count1} → {m.count2} transactions</p>
        </article>
      ))}
    </section>
  )
}

export function ComparisonView({ data, source }: { data: Txn[]; source: Source }) {
  const MONTHS = comparisonMonths(data)
  const CATEGORIES = categoryOrder(data)
  const monthOptions = MONTHS.map((m) => ({ value: m, label: m }))
  // Selections survive leaving the page; a month or category that is no longer in the data falls back to the default.
  const [first, setFirst] = usePersisted('comparison.first', MONTHS.at(-2) ?? '', (v) => MONTHS.includes(v))
  const [second, setSecond] = usePersisted('comparison.second', MONTHS.at(-1) ?? '', (v) => MONTHS.includes(v))
  const [showAll, setShowAll] = usePersisted('comparison.showAll', true, (v) => typeof v === 'boolean')
  const [picked, setPicked] = usePersisted('comparison.picked', CATEGORIES.slice(0, 3), (v) => Array.isArray(v) && v.every((c) => CATEGORIES.includes(c))) // default: the app's first three categories
  const [trendPick, setTrendPick] = usePersisted<string | null>('comparison.trend', null, (v) => v === null || typeof v === 'string')

  if (MONTHS.length < 2) return <p>You need at least two months of transaction data for comparison. Please add more transaction data.</p>

  const trendOptions = showAll ? CATEGORIES : picked
  const trendCategory = trendPick !== null && trendOptions.includes(trendPick) ? trendPick : trendOptions[0]
  // A month with nothing in this category is $0, not a skipped point. (The old app joined the line across the gap.)
  const have = new Map(trendCategory ? categoryTrend(data, trendCategory).map((p) => [p.month, p.amount]) : [])
  const trendRows = MONTHS.map((month) => ({ month, amount: have.get(month) ?? 0 }))

  const r = first === second ? null : compare(data, first, second, showAll ? undefined : picked)

  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Category Comparison</h1>
        <SourceNote source={source} />
        <p className="mt-2 max-w-prose text-sm">See how each category changed between two months and what caused it.</p>
      </header>

      <section aria-label="Choices" className="space-y-4 rounded-2xl border border-border bg-card p-5 shadow-card">
        <div className="grid max-w-xl gap-4 sm:grid-cols-2">
          <Select label="Select First Month" value={first} options={monthOptions} onChange={setFirst} />
          <Select label="Select Second Month" value={second} options={monthOptions} onChange={setSecond} />
        </div>
        <label className="flex min-h-11 items-center gap-3 text-sm font-semibold">
          <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} className="size-5 accent-primary" />
          Show All Categories
        </label>
        {showAll ? null : (
          <fieldset className="flex flex-wrap gap-x-6">
            <legend className="text-sm font-semibold">Select Categories to Compare</legend>
            {CATEGORIES.map((c) => (
              <label key={c} className="flex min-h-11 items-center gap-2 text-sm">
                <input type="checkbox" checked={picked.includes(c)} className="size-5 accent-primary"
                  onChange={(e) => setPicked(CATEGORIES.filter((x) => (x === c ? e.target.checked : picked.includes(x))))} />
                {c}
              </label>
            ))}
          </fieldset>
        )}
      </section>

      {r === null ? <p role="status">Choose two different months to compare.</p> : (
        <>
          <section aria-labelledby="cmp-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
            <h2 id="cmp-h" className="text-xl font-semibold">Category Comparison: {first} vs {second}</h2>
            {r.table.length ? (
              <>
                <div role="img" aria-label={`Bar chart of the change in spending per category from ${monthLabel(first)} to ${monthLabel(second)}. Bars above zero are increases, bars below zero are decreases. The table below lists every value.`} className="h-[400px]">
                  <ResponsiveContainer>
                    <BarChart data={r.table} margin={{ left: 8, right: 16 }}>
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey="category" /><YAxis tickFormatter={compact} width={64} />
                      <Tooltip formatter={(v) => signed(Number(v))} cursor={{ fill: 'var(--color-primary-soft)' }} />
                      <ReferenceLine y={0} stroke="var(--color-foreground)" />
                      <Bar dataKey="diff" name="Change in Amount" radius={[6, 6, 0, 0]} maxBarSize={56} isAnimationActive={false}>
                        {r.table.map((x) => <Cell key={x.category} fill={x.diff > 0 ? 'var(--color-negative)' : 'var(--color-positive)'} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="overflow-x-auto">
                  <Sortable rows={r.table} cols={[['Category', (x) => x.category], [first, (x) => x.m1, 'text-right'], [second, (x) => x.m2, 'text-right'], ['Difference', (x) => x.diff, 'text-right'], ['% Change', (x) => x.pct, 'text-right']]}>{(sorted, head) => (
                    <table className="w-full text-sm">
                    <thead><tr className="border-b border-border text-left">
                      {head}
                    </tr></thead>
                    <tbody>{sorted.map((x) => (
                      <tr key={x.category} className="border-b border-border-soft">
                        <td className="py-2">{x.category}</td><td className="tnum py-2 text-right">{formatMoney(x.m1)}</td>
                        <td className="tnum py-2 text-right">{formatMoney(x.m2)}</td><td className="tnum py-2 text-right">{signed(x.diff)}</td>
                        <td className="tnum py-2 text-right">{pct(x.pct)}</td>
                      </tr>
                    ))}</tbody>
                  </table>
                  )}</Sortable>
                </div>
                <p className="text-sm text-muted-foreground">A category with no spending in the first month shows 0.0%, since a percentage needs something to compare against.</p>
              </>
            ) : <p>No spending in these categories for these months.</p>}
          </section>

          <section aria-labelledby="why-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
            <h2 id="why-h" className="text-xl font-semibold">What Caused The Changes?</h2>
            <Movers title="Notable Spending Increases" movers={r.increases} up m1={first} />
            <Movers title="Notable Spending Decreases" movers={r.decreases} up={false} m1={first} />
            {r.increases.length || r.decreases.length ? (
              <p className="text-sm text-muted-foreground">Merchants are matched ignoring capital letters but added up by their exact spelling, so a merchant whose spelling changed between the months shows as new, with the old spelling listed separately.</p>
            ) : <p>Nothing changed between these months.</p>}
          </section>
        </>
      )}

      <section aria-labelledby="trend-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="trend-h" className="text-xl font-semibold">Category Spending Trends</h2>
        {trendCategory === undefined ? <p>Select at least one category above.</p> : (
          <>
            <Select label="Select a Category to View Trend" value={trendCategory} options={trendOptions.map((c) => ({ value: c, label: c }))} onChange={setTrendPick} />
            <div role="img" aria-label={`Line chart of monthly spending on ${trendCategory}, ${monthLabel(MONTHS[0])} to ${monthLabel(MONTHS.at(-1)!)}. The table below lists every month.`} className="h-[400px]">
              <ResponsiveContainer>
                <LineChart data={trendRows} margin={{ left: 8, right: 16 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="month" tickFormatter={monthLabel} /><YAxis tickFormatter={compact} width={64} />
                  <Tooltip labelFormatter={(m) => monthLabel(String(m))} formatter={money} />
                  <Line dataKey="amount" name={trendCategory} stroke="var(--color-primary)" strokeWidth={2} dot isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <details className="rounded-xl border border-border px-4 py-1">
              <summary className="min-h-11 cursor-pointer text-sm font-semibold">View the monthly totals as a table</summary>
              <Sortable rows={trendRows} cols={[['Month', (x) => x.month], [trendCategory, (x) => x.amount, 'text-right']]}>{(sorted, head) => (
                <table className="mt-2 w-full text-sm">
                <thead><tr className="border-b border-border text-left">{head}</tr></thead>
                <tbody>{sorted.map((x) => <tr key={x.month} className="border-b border-border-soft"><td className="py-2">{monthLabel(x.month)}</td><td className="tnum py-2 text-right">{formatMoney(x.amount)}</td></tr>)}</tbody>
              </table>
              )}</Sortable>
            </details>
          </>
        )}
      </section>
    </div>
  )
}

export default function ComparisonPage() {
  return <Live path="/api/transactions" demo={demo}>{(d, s) => <ComparisonView data={d} source={s} />}</Live>
}
