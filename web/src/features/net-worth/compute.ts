import { roundHalfEven } from '@/lib/money'
import { cmp, colorMap } from '@/lib/palette'

// Port of the Streamlit "Net Worth" overview tab (Expense_app.py, nw_overview_tab).
// Verified against golden/expected.json by compute.test.ts. Keep the pandas quirks noted below.

export type Account = { id: string; bank_name: string | null; account_type: string | null; owner: string | null }
export type Balance = { account_id: string; month: string; balance: number }
export type Freq = 'Monthly' | 'Yearly'
export type Slice = { name: string; balance: number }
export type TrendPoint = { owner: string; period: string; balance: number }
export type TypePoint = { account_type: string; period: string; balance: number }

export const TOTAL_COLOR = '#0f172a' // near-black: the one line that is not a category, and it reads on white (the old amber did not)

const has = (v: string | null): v is string => v != null && v !== '' // a blank CSV cell is NaN in pandas; groupby drops it

// Substring test, as in the app: "Vanguard Admiral Fund" contains "ira", so it counts as retirement.
const isRetirement = (type: string | null) => /401k|ira|roth/.test((type ?? '').toLowerCase())

function sumBy<T>(items: T[], key: (t: T) => string | null, val: (t: T) => number): Map<string, number> {
  const m = new Map<string, number>()
  for (const it of items) {
    const k = key(it)
    if (has(k)) m.set(k, (m.get(k) ?? 0) + val(it))
  }
  return m
}

export function netWorth(accounts: Account[], balances: Balance[], freq: Freq) {
  if (!accounts.length || !balances.length) return null // app shows "Add accounts and balances..."
  const byId = new Map(accounts.map((a) => [a.id, a]))
  // inner join (balances of deleted accounts vanish), oldest month first; ties keep input order
  const rows = balances
    .map((b, i) => ({ b, a: byId.get(b.account_id), i }))
    .filter((r): r is { b: Balance; a: Account; i: number } => r.a !== undefined)
    .sort((x, y) => cmp(x.b.month, y.b.month) || x.i - y.i)
  if (!rows.length) return null

  // each account's most recent balance, regardless of month ("as of today")
  const latest = new Map<string, (typeof rows)[number]>()
  for (const r of rows) latest.set(r.a.id, r)
  const snap = [...latest.values()]
  const total = snap.reduce((s, r) => s + r.b.balance, 0)
  const retirement = snap.filter((r) => isRetirement(r.a.account_type)).reduce((s, r) => s + r.b.balance, 0)
  const invest = total - retirement
  const pct = (x: number) => (total ? `${roundHalfEven((x / total) * 100)}% of total` : '')

  const breakdown = (key: (a: Account) => string | null) =>
    [...sumBy(snap, (r) => key(r.a), (r) => r.b.balance)]
      .map(([name, balance]): Slice => ({ name, balance }))
      .sort((x, y) => y.balance - x.balance || cmp(x.name, y.name))

  // trend: a snapshot, not a flow. Take each account's LAST balance inside the period (summing would double-count a year).
  const period = (m: string) => (freq === 'Monthly' ? `${m.slice(0, 7)}-01` : `${m.slice(0, 4)}-01-01`)
  const perAcct = new Map<string, { period: string; balance: number; owner: string | null; type: string | null }>()
  for (const r of rows) {
    const p = period(r.b.month)
    perAcct.set(`${r.a.id}|${p}`, { period: p, balance: r.b.balance, owner: r.a.owner, type: r.a.account_type })
  }
  const pts = [...perAcct.values()]
  const keyed = (rows2: typeof pts, f: (p: (typeof pts)[number]) => string | null) => {
    const m = new Map<string, { period: string; name: string; balance: number }>()
    for (const p of rows2) {
      const name = f(p)
      if (!has(name)) continue
      const k = `${p.period}|${name}`
      m.set(k, { period: p.period, name, balance: (m.get(k)?.balance ?? 0) + p.balance })
    }
    return [...m.values()].sort((x, y) => cmp(x.period, y.period) || cmp(x.name, y.name)) // pandas groupby order: period, then name
  }
  const totals = [...sumBy(pts, (p) => p.period, (p) => p.balance)]
    .map(([p, balance]): TrendPoint => ({ owner: 'Total', period: p, balance }))
    .sort((x, y) => cmp(x.period, y.period))
  const trend = [...totals, ...keyed(pts, (p) => p.owner).map((o): TrendPoint => ({ owner: o.name, period: o.period, balance: o.balance }))]
  const byType = keyed(pts, (p) => p.type).map((o): TypePoint => ({ account_type: o.name, period: o.period, balance: o.balance }))

  const bank = breakdown((a) => a.bank_name)
  const type = breakdown((a) => a.account_type)
  const owner = breakdown((a) => a.owner)
  return {
    kpis: { total, invest, retirement, investCaption: pct(invest), retirementCaption: pct(retirement) },
    breakdown: { bank, type, owner },
    colors: {
      bank: colorMap(bank.map((s) => s.name)), type: colorMap(type.map((s) => s.name)), owner: colorMap(owner.map((s) => s.name)),
      trendOwner: { ...colorMap(pts.map((p) => p.owner).filter(has)), Total: TOTAL_COLOR } as Record<string, string>,
      trendType: colorMap(pts.map((p) => p.type).filter(has)),
    },
    trend, byType,
  }
}
