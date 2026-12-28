import { Cell, Legend, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts'
import { DateField, Segmented, Select } from '@/components/fields'
import { Kpi } from '@/components/Kpi'
import { formatMoney } from '@/lib/money'
import { insideLabel, outsideLabel } from '@/components/pieLabels'
import { Crown, Receipt, Wallet } from 'lucide-react'
import { RankBars } from '@/components/RankBars'
import { cycleColors } from '@/lib/palette'
import { usePersisted } from '@/lib/persist'
import { addDays, breakdown, filterTxns, rings, subcategoryChoices, topMerchants, type Filter, type Period, type SubRow } from './compute'
import { DEMO_TODAY, demo } from './demo'
import { Live, SourceNote, type Source } from '@/lib/api'
import type { Txn } from '@/lib/types'
import { Sortable, type Col } from '@/components/Sortable'

type Kind = 'preset' | 'custom' | 'month'
const KINDS: { value: Kind; label: string }[] = [{ value: 'preset', label: 'Preset Periods' }, { value: 'custom', label: 'Custom Date Range' }, { value: 'month', label: 'Specific Month/Year' }]
const PERIODS = (['All Time', 'Last 30 Days', 'Last 3 Months', 'Last 6 Months', 'Last Year'] as Period[]).map((p) => ({ value: p, label: p }))
const VIEWS = [{ value: 'cat', label: 'Categories Only' }, { value: 'sub', label: 'Categories with Subcategories' }] as const
const ALL = '__all__', NONE = '__none__'
const monthName = (m: number) => new Date(Date.UTC(2000, m - 1, 1)).toLocaleDateString('en-US', { month: 'long', timeZone: 'UTC' })
const money = (v: unknown) => formatMoney(Number(v))

const TODAY = new Date().toISOString().slice(0, 10) // "today" for the preset periods (demo data uses its own fixed date)

export function CategoryView({ data, source, today }: { data: Txn[]; source: Source; today: string }) {
  const DATES = data.map((r) => r.Date.slice(0, 10)).sort()
  const YEARS = [...new Set(DATES.map((d) => Number(d.slice(0, 4))))]
  const monthsOf = (y: number) => [...new Set(DATES.filter((d) => d.startsWith(`${y}-`)).map((d) => Number(d.slice(5, 7))))].sort((a, b) => a - b)
  const COLORS = cycleColors(data.flatMap((r) => (r.Enhanced_Category ? [r.Enhanced_Category] : []))) // from ALL data, so a category keeps its colour across filters
  // Selections survive leaving the page; a saved category or sub-category that no longer exists is already ignored below.
  const [kind, setKind] = usePersisted<Kind>('category.kind', 'preset', (v) => KINDS.some((k) => k.value === v))
  const [period, setPeriod] = usePersisted<Period>('category.period', 'All Time', (v) => PERIODS.some((p) => p.value === v))
  const [start, setStart] = usePersisted('category.start', addDays(today, -30), (v) => typeof v === 'string')
  const [end, setEnd] = usePersisted('category.end', today, (v) => typeof v === 'string')
  const [year, setYear] = usePersisted('category.year', YEARS.at(-1)!, (v) => YEARS.includes(v))
  const [monthPick, setMonthPick] = usePersisted<number | null>('category.month', null, (v) => v === null || Number.isInteger(v))
  const [view, setView] = usePersisted<'cat' | 'sub'>('category.view', 'cat', (v) => v === 'cat' || v === 'sub')
  const [catPick, setCatPick] = usePersisted<string | null>('category.cat', null, (v) => v === null || typeof v === 'string')
  const [subPick, setSubPick] = usePersisted('category.sub', ALL, (v) => typeof v === 'string')

  const months = monthsOf(year)
  const month = monthPick !== null && months.includes(monthPick) ? monthPick : months.at(-1)! // default: the latest month with data
  const filter: Filter = kind === 'preset' ? { kind, period } : kind === 'custom' ? { kind, start, end } : { kind, year, month }
  const { rows, description } = filterTxns(data, filter, today) // cheap; React Compiler memoizes
  const b = breakdown(rows)
  const ring = rings(b) // outer ring of the two-ring donut: grouped under their category

  const category = b.categories.some((c) => c.category === catPick) ? catPick! : b.categories[0]?.category // default: the biggest category
  const subs = category ? subcategoryChoices(rows, category) : []
  const sub = subs.length > 1 && (subPick === NONE ? subs.includes(null) : subs.includes(subPick)) ? subPick : ALL
  const merchants = category ? topMerchants(rows, category, sub === ALL ? undefined : sub === NONE ? null : sub) : []
  const denom = !category ? 0 : sub === ALL ? (b.categories.find((c) => c.category === category)?.amount ?? 0) : (b.subcategories.find((x) => x.category === category && x.sub === (sub === NONE ? null : sub))?.amount ?? 0)
  const uncategorised = b.total - b.categories.reduce((s, c) => s + c.amount, 0)

  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Expense by Category</h1>
        <p className="mt-1 text-muted-foreground">Where the money went in a period, and which merchants account for it.</p>
        <SourceNote source={source} />
      </header>

      <div className="space-y-4 rounded-2xl border border-border bg-card p-5 shadow-card">
        <Segmented legend="Select Time Filter Type" value={kind} options={KINDS} onChange={setKind} />
        <div className="grid max-w-md grid-cols-2 gap-4">
          {kind === 'preset' ? <Select label="Select Time Period" value={period} options={PERIODS} onChange={setPeriod} /> : null}
          {kind === 'custom' ? <>
            <DateField label="Start Date" value={start} min={DATES[0]} max={today} onChange={setStart} />
            <DateField label="End Date" value={end} min={DATES[0]} max={today} onChange={setEnd} />
          </> : null}
          {kind === 'month' ? <>
            <Select label="Select Year" value={year} options={YEARS.map((y) => ({ value: y, label: String(y) }))} onChange={(y) => { setYear(y); setMonthPick(null) }} />
            <Select label="Select Month" value={month} options={months.map((m) => ({ value: m, label: monthName(m) }))} onChange={setMonthPick} />
          </> : null}
        </div>
      </div>

      {rows.length === 0 ? <p role="status">No transactions found for the selected time period.</p> : (
        <>
          <div className="grid gap-4 sm:grid-cols-3">
            <Kpi icon={Wallet} label="Total Expenses" value={formatMoney(b.total)} />
            <Kpi icon={Receipt} label="Number of Transactions" value={String(b.count)} />
            {b.categories[0] ? <Kpi icon={Crown} label="Biggest Category" value={b.categories[0].category} caption={`${formatMoney(b.categories[0].amount)} · ${b.categories[0].pct.toFixed(1)}% of spending`} /> : null}
          </div>
          <Segmented legend="Select View" value={view} options={[...VIEWS]} onChange={setView} />
          <section aria-labelledby="dist-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
            <h2 id="dist-h" className="text-xl font-semibold">{view === 'cat' ? 'Expense Distribution by Category' : 'Expense Distribution by Category and Subcategory'} ({description})</h2>
            <div className="grid items-start gap-6 md:grid-cols-[3fr_2fr]">
              <div role="img" aria-label={`Donut chart of expenses by ${view === 'cat' ? 'category' : 'category and subcategory'} for ${description}. The table beside it lists every value.`} className="relative h-80">
                {view === 'cat' ? <div aria-hidden="true" className="pointer-events-none absolute inset-0 grid place-items-center pb-8"><div className="text-center"><p className="text-xs font-medium text-muted-foreground">Total</p><p className="tnum text-xl font-bold">{formatMoney(b.total)}</p></div></div> : null}
                <ResponsiveContainer>
                  <PieChart>
                    {view === 'cat' ? (
                      <Pie data={b.categories} dataKey="amount" nameKey="category" innerRadius="48%" outerRadius="74%" stroke="var(--color-card)" label={outsideLabel} isAnimationActive={false}>
                        {b.categories.map((c) => <Cell key={c.category} fill={COLORS[c.category]} />)}
                      </Pie>
                    ) : (<>
                      <Pie data={b.categories} dataKey="amount" nameKey="category" innerRadius="22%" outerRadius="52%" stroke="var(--color-card)" label={insideLabel} labelLine={false} isAnimationActive={false}>
                        {b.categories.map((c) => <Cell key={c.category} fill={COLORS[c.category]} />)}
                      </Pie>
                      <Pie data={ring.map((s) => ({ ...s, name: `${s.category} > ${s.sub}` }))} dataKey="amount" nameKey="name" innerRadius="56%" outerRadius="74%" stroke="var(--color-card)" label={outsideLabel} isAnimationActive={false}>
                        {ring.map((s) => <Cell key={`${s.category}>${s.sub}`} fill={COLORS[s.category]} fillOpacity={0.65} />)}
                      </Pie>
                    </>)}
                    <Tooltip formatter={money} />{view === 'cat' ? <Legend /> : null}
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto">
                <Sortable rows={(view === 'cat' ? b.categories.map((c) => ({ ...c, sub: '' })) : b.subcategories)} cols={[['Category', (x) => x.category], ...(view === 'sub' ? [['Subcategory', (x) => x.sub] satisfies Col<SubRow>] : []), ['Amount', (x) => x.amount, 'text-right'], ['%', (x) => x.pct, 'text-right']]}>{(sorted, head) => (
                  <table className="w-full text-sm">
                  <thead><tr className="border-b border-border text-left">
                    {head}</tr></thead>
                  <tbody>
                    {sorted.map((x) => (
                      <tr key={`${x.category}>${x.sub}`} className="border-b border-border-soft">
                        <td className="py-2"><span aria-hidden="true" className="mr-2 inline-block size-3 rounded-xs align-middle" style={{ background: COLORS[x.category] }} />{x.category}</td>
                        {view === 'sub' ? <td className="py-2">{x.sub}</td> : null}
                        <td className="tnum py-2 text-right">{formatMoney(x.amount)}</td><td className="tnum py-2 text-right">{x.pct.toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                )}</Sortable>
              </div>
            </div>
            {uncategorised > 0.004 ? <p className="text-sm text-muted-foreground">Total Expenses includes {formatMoney(uncategorised)} from transactions with no category, which the chart and table can't show.</p> : null}
          </section>

          {category ? (
            <section aria-labelledby="merch-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
              <h2 id="merch-h" className="text-xl font-semibold">Top Merchants by Selected Category</h2>
              <div className="grid max-w-md grid-cols-2 gap-4">
                <Select label="Select Category" value={category} options={b.categories.map((c) => ({ value: c.category, label: c.category }))} onChange={(c) => { setCatPick(c); setSubPick(ALL) }} />
                {subs.length > 1 ? <Select label="Select Subcategory" value={sub} onChange={setSubPick}
                  options={[{ value: ALL, label: 'All Subcategories' }, ...subs.map((s) => ({ value: s ?? NONE, label: s ?? '(No subcategory)' }))]} /> : null}
              </div>
              <h3 className="text-base font-semibold">Top 10 Merchants in {category}</h3>
              <RankBars colors={{ [category]: COLORS[category]! }} rows={merchants.map((m) => ({ name: m.description, amount: m.amount, share: denom > 0 ? (m.amount / denom) * 100 : 0 }))} fill={COLORS[category]} />
              <details className="rounded-xl border border-border px-4 py-1">
                <summary className="min-h-11 cursor-pointer text-sm font-semibold">View the merchants as a table</summary>
                <Sortable rows={merchants} cols={[['Merchant', (m) => m.description], ['Amount', (m) => m.amount, 'text-right']]}>{(sorted, head) => (
                  <table className="mt-2 w-full text-sm">
                  <thead><tr className="border-b border-border text-left">{head}</tr></thead>
                  <tbody>{sorted.map((m) => <tr key={m.description} className="border-b border-border-soft"><td className="py-2">{m.description}</td><td className="tnum py-2 text-right">{formatMoney(m.amount)}</td></tr>)}</tbody>
                </table>
                )}</Sortable>
              </details>
            </section>
          ) : null}
        </>
      )}
    </div>
  )
}

export default function CategoryPage() {
  return (
    <Live path="/api/transactions" demo={demo} isEmpty={(d) => !d.length} empty="No expenses yet. Import transactions to see them by category.">
      {(d, s) => <CategoryView data={d} source={s} today={s === 'demo' ? DEMO_TODAY : TODAY} />}
    </Live>
  )
}
