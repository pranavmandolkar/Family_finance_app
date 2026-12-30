import { useState, type ReactNode } from 'react'
import { ArrowLeftRight, CalendarRange, Download, Tags, Trash2, Upload, Users } from 'lucide-react'
import { CardTabs } from '@/components/fields'
import { Live, SourceNote, type Source } from '@/lib/api'
import { usePersisted } from '@/lib/persist'
import { formatMoney } from '@/lib/money'
import { amountBounds, filterTransactions, lastByBank, options, toCsv, type TxRow } from './compute'
import { demo } from './demo'
import { MultiPick } from './MultiPick'
import { CategoriesPanel } from './CategoriesPanel'
import { api } from './rules'
import { BanksPanel } from './BanksPanel'
import { PrepaidExpenses } from './PrepaidExpenses'
import { SharedExpenses } from './SharedExpenses'
import { DuplicatesPanel } from './DuplicatesPanel'
import { SimpleFinPanel } from './SimpleFinPanel'
import { UploadPanel } from './UploadPanel'
import { useSort, type Col } from '@/components/Sortable'

const PAGE = 100
const TABS = [
  { value: 'details', label: 'Transaction Details', hint: 'Search, filter and export every transaction', icon: ArrowLeftRight },
  { value: 'categories', label: 'Category Management', hint: 'Rules that decide how spending is categorized', icon: Tags },
  { value: 'upload', label: 'Transactions Files Upload', hint: 'Add bank files and review duplicates', icon: Upload },
  { value: 'shared', label: 'Shared Expenses', hint: 'Bills you split with friends', icon: Users },
  { value: 'prepaid', label: 'Prepaid Expenses', hint: 'Payments that cover several months', icon: CalendarRange },
] as const

const Chip = ({ children }: { children: string | null }) => (children ? <span className="inline-block rounded-full bg-primary-soft px-2.5 py-0.5 text-xs font-semibold text-primary-deep">{children}</span> : <>—</>)

type Selection = { ids: Set<string>; toggle: (id: string) => void; page: (ids: string[], on: boolean) => void }

const COLS: Col<TxRow>[] = [['Date', (r) => r.Date.slice(0, 10)], ['Description', (r) => r.Description], ['Category', (r) => r.Category], ['Enhanced Category', (r) => r.Enhanced_Category],
  ['Sub-category', (r) => r.Sub_Category], ['Amount', (r) => r.Amount, 'text-right'], ['Bank', (r) => r.Bank]]
const TH = 'py-3 pr-3 font-semibold'

function Table({ rows, head, caption, pick }: { rows: TxRow[]; head: ReactNode; caption: string; pick?: Selection }) {
  const ids = rows.flatMap((r) => (r.id ? [r.id] : []))
  const all = ids.length > 0 && ids.every((i) => pick?.ids.has(i))
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead><tr className="border-b border-border text-left">
          {pick ? <th className="w-10 py-3 pr-2"><input type="checkbox" checked={all} onChange={(e) => pick.page(ids, e.target.checked)} aria-label="Select every row on this page" className="size-5 accent-primary" /></th> : null}
          {head}
        </tr></thead>
        <tbody>{rows.map((r, i) => (
          <tr key={r.id ?? i} className={`border-b border-border-soft ${r.id && pick?.ids.has(r.id) ? 'bg-primary-soft' : ''}`}>
            {pick ? <td className="py-3 pr-2">{r.id ? <input type="checkbox" checked={pick.ids.has(r.id)} onChange={() => pick.toggle(r.id!)} aria-label={`Select ${r.Description}, ${r.Date.slice(0, 10)}, ${formatMoney(r.Amount)}`} className="size-5 accent-primary" /> : null}</td> : null}
            <td className="tnum py-3 pr-3 whitespace-nowrap text-muted-foreground">{r.Date.slice(0, 10)}</td><td className="py-3 pr-3 font-medium">{r.Description}</td>
            <td className="py-3 pr-3 text-muted-foreground">{r.Category ?? '—'}</td><td className="py-3 pr-3"><Chip>{r.Enhanced_Category}</Chip></td><td className="py-3 pr-3 text-muted-foreground">{r.Sub_Category ?? '—'}</td>
            <td className={`tnum py-3 pr-3 text-right font-semibold ${r.Amount < 0 ? 'text-negative' : ''}`}>{formatMoney(r.Amount)}{r.Share != null ? <span className="block text-xs font-medium text-muted-foreground">{r.Share === 0 ? 'not counted' : `my share ${formatMoney(r.Share)}`}</span> : null}{r.Prepaid ? <span className="block text-xs font-medium text-muted-foreground">spread to {r.Prepaid.cancelled ?? r.Prepaid.end}</span> : null}</td>
            <td className="py-3">{r.Bank ? <span className="inline-block rounded-full bg-border-soft px-2.5 py-0.5 text-xs font-medium text-charcoal">{r.Bank}</span> : '—'}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  )
}

const MAX_DELETE = 500 // the API's limit per request
const SHOWN = 10 // rows named in the confirmation

function Details({ rows, onChanged }: { rows: TxRow[]; onChanged: () => void }) {
  const allBanks = options(rows, 'Bank'), allCats = options(rows, 'Enhanced_Category'), bounds = amountBounds(rows)
  // The filters survive leaving the page; a bank or category that was renamed or removed since resets that filter to "everything".
  const within = (all: (string | null)[]) => (v: (string | null)[] | null) => v === null || (Array.isArray(v) && v.every((x) => all.includes(x)))
  const [banks, setBanks] = usePersisted<(string | null)[] | null>('tx.banks', null, within(allBanks)) // null = everything, as the app starts
  const [cats, setCats] = usePersisted<(string | null)[] | null>('tx.cats', null, within(allCats))
  const [min, setMin] = usePersisted<string | null>('tx.min', null, (v) => v === null || typeof v === 'string')
  const [max, setMax] = usePersisted<string | null>('tx.max', null, (v) => v === null || typeof v === 'string')
  const [search, setSearch] = usePersisted('tx.search', '', (v) => typeof v === 'string')
  const [page, setPage] = useState(0)
  const [picked, setPicked] = useState<Set<string>>(new Set())
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)
  const [share, setShare] = useState('')
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const canDelete = rows.some((r) => r.id)
  const chosen = rows.filter((r) => r.id && picked.has(r.id)) // rows that are gone after a refetch drop out of the selection by themselves

  async function saveShare(value: number | null, ok: string) {
    setBusy(true)
    const r = await api('PUT', '/api/shares', { ids: chosen.map((x) => x.id!), share: value })
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setPicked(new Set()); setConfirming(false); setShare('')
    setMsg({ ok, error: null })
    onChanged()
  }
  async function remove() {
    setBusy(true)
    const r = await api<{ deleted: number }>('POST', '/api/transactions/delete', { ids: chosen.map((x) => x.id!) })
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setPicked(new Set()); setConfirming(false)
    setMsg({ ok: `Deleted ${r.data.deleted} transaction${r.data.deleted === 1 ? '' : 's'}.`, error: null })
    onChanged()
  }
  const pick: Selection | undefined = canDelete ? {
    ids: picked,
    toggle: (id) => { const n = new Set(picked); if (!n.delete(id)) n.add(id); setPicked(n); setConfirming(false) },
    page: (ids, on) => { const n = new Set(picked); for (const i of ids) { if (on) n.add(i); else n.delete(i) } setPicked(n); setConfirming(false) },
  } : undefined

  const { rows: shown, error } = filterTransactions(rows, {
    banks: banks ?? allBanks, categories: cats ?? allCats, min: min === null || min === '' ? bounds.min : Number(min), max: max === null || max === '' ? bounds.max : Number(max), search,
  })
  const main = useSort(shown, COLS, TH, () => setPage(0)) // sorts every filtered row, not just the page you are on
  const latest = useSort(lastByBank(shown), COLS, TH)
  const pages = Math.max(1, Math.ceil(shown.length / PAGE))
  const current = Math.min(page, pages - 1)

  function download() {
    const url = URL.createObjectURL(new Blob([toCsv(main.rows)], { type: 'text/csv' }))
    const a = Object.assign(document.createElement('a'), { href: url, download: 'filtered_transactions.csv' })
    a.click()
    URL.revokeObjectURL(url)
  }
  const field = 'mt-1 block min-h-11 w-full rounded-sm border border-input bg-card px-3'

  return (
    <div className="space-y-6">
      <div className="space-y-4 rounded-2xl border border-border bg-card p-5 shadow-card">
      <div className="grid gap-4 md:grid-cols-3">
        <MultiPick label="Filter by Bank" all={allBanks} selected={banks ?? allBanks} onChange={(v) => { setBanks(v); setPage(0) }} />
        <MultiPick label="Filter by Category" all={allCats} selected={cats ?? allCats} onChange={(v) => { setCats(v); setPage(0) }} />
        <div className="grid grid-cols-2 gap-3">
          <label className="block text-sm"><span className="font-semibold">Min amount</span>
            <input type="number" step="0.01" className={field} value={min ?? String(bounds.min)} onChange={(e) => { setMin(e.target.value); setPage(0) }} /></label>
          <label className="block text-sm"><span className="font-semibold">Max amount</span>
            <input type="number" step="0.01" className={field} value={max ?? String(bounds.max)} onChange={(e) => { setMax(e.target.value); setPage(0) }} /></label>
        </div>
      </div>
      <label className="block max-w-md text-sm"><span className="font-semibold">Search Transactions</span>
        <input type="search" className={field} value={search} onChange={(e) => { setSearch(e.target.value); setPage(0) }} aria-describedby="search-help" />
        <span id="search-help" className="text-xs text-muted-foreground">Matches the description or the bank&apos;s category, ignoring case. It is a pattern, so a|b finds either.</span>
      </label>
      {error ? <p role="alert" className="text-sm font-semibold text-alert">{error} The list below is not filtered by it.</p> : null}
      </div>

      <div className="space-y-4 rounded-2xl border border-border bg-card p-5 shadow-card">
      <p role="status" className="text-sm font-semibold">{shown.length} transaction{shown.length === 1 ? '' : 's'}{pages > 1 ? `, showing ${current * PAGE + 1}–${Math.min(shown.length, (current + 1) * PAGE)}` : ''}</p>
      {chosen.length ? (
        <div className="space-y-3 rounded-xl border border-border bg-primary-soft p-4 text-sm">
          <div className="flex flex-wrap items-center gap-3">
            <p role="status" className="font-semibold">{chosen.length} selected</p>
            <button type="button" onClick={() => setConfirming(true)} disabled={chosen.length > MAX_DELETE} className="inline-flex min-h-11 items-center gap-2 rounded-lg px-3 font-semibold text-alert hover:bg-alert/10 disabled:opacity-50"><Trash2 aria-hidden="true" className="size-4" />Delete selected…</button>
            <button type="button" onClick={() => { setPicked(new Set()); setConfirming(false) }} className="min-h-11 rounded-lg border border-input bg-card px-3 font-semibold hover:bg-primary-soft">Clear selection</button>
            {chosen.length > MAX_DELETE ? <span role="alert" className="font-semibold text-alert">At most {MAX_DELETE} at a time.</span> : null}
          </div>
          <div className="flex flex-wrap items-end gap-3">
            {chosen.length === 1 ? (
              <form className="flex items-end gap-3" onSubmit={(e) => { e.preventDefault(); void saveShare(Number(share), `Reports now count ${formatMoney(Number(share))} of ${chosen[0]!.Description}.`) }}>
                <label className="block"><span className="font-semibold">My share of {formatMoney(chosen[0]!.Amount)}</span>
                  <input required type="number" inputMode="decimal" min="0" max={Math.max(0, chosen[0]!.Amount)} step="0.01" value={share} onChange={(e) => setShare(e.target.value)} className="mt-1 block min-h-11 w-40 rounded-lg border border-input bg-card px-3" /></label>
                <button type="submit" disabled={busy} className="min-h-11 rounded-lg bg-primary px-4 font-semibold text-primary-foreground hover:bg-primary-press disabled:opacity-50">Save share</button>
              </form>
            ) : null}
            <button type="button" disabled={busy || chosen.length > MAX_DELETE} onClick={() => void saveShare(0, 'Marked as settlement: reports no longer count it.')} className="min-h-11 rounded-lg border border-input bg-card px-3 font-semibold hover:bg-primary-soft disabled:opacity-50">Mark as settlement</button>
            {chosen.some((r) => r.Share != null) ? <button type="button" disabled={busy || chosen.length > MAX_DELETE} onClick={() => void saveShare(null, 'Reports count the full amount again.')} className="min-h-11 rounded-lg border border-input bg-card px-3 font-semibold hover:bg-primary-soft disabled:opacity-50">Count the full amount</button> : null}
          </div>
          {confirming ? (
            <div role="group" aria-label="Confirm delete" className="space-y-2 rounded-xl border border-alert/40 bg-card p-3">
              <p className="font-semibold">Delete {chosen.length} transaction{chosen.length === 1 ? '' : 's'} permanently? This cannot be undone.</p>
              <ul className="list-disc pl-6">{chosen.slice(0, SHOWN).map((r) => <li key={r.id}>{r.Date.slice(0, 10)}, {r.Description}, {formatMoney(r.Amount)}{r.Bank ? `, ${r.Bank}` : ''}</li>)}</ul>
              {chosen.length > SHOWN ? <p>and {chosen.length - SHOWN} more</p> : null}
              <div className="flex gap-3">
                <button type="button" disabled={busy} onClick={() => void remove()} className="min-h-11 rounded-lg bg-alert px-4 font-semibold text-white disabled:opacity-50">{busy ? 'Deleting…' : `Delete ${chosen.length}`}</button>
                <button type="button" onClick={() => setConfirming(false)} className="min-h-11 rounded-lg border border-input px-4 font-semibold hover:bg-primary-soft">Cancel</button>
              </div>
            </div>
          ) : null}
        </div>
      ) : null}
      {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : msg.ok ? <p role="status" className="text-sm font-semibold">{msg.ok}</p> : null}
      <Table head={main.head} rows={main.rows.slice(current * PAGE, (current + 1) * PAGE)} caption="Filtered transactions" pick={pick} />
      {pages > 1 ? (
        <div className="flex items-center gap-3 text-sm">
          <button type="button" disabled={current === 0} onClick={() => setPage(current - 1)} className="min-h-11 rounded-lg border border-input px-4 font-semibold hover:bg-primary-soft disabled:opacity-50">Previous</button>
          <span>Page {current + 1} of {pages}</span>
          <button type="button" disabled={current >= pages - 1} onClick={() => setPage(current + 1)} className="min-h-11 rounded-lg border border-input px-4 font-semibold hover:bg-primary-soft disabled:opacity-50">Next</button>
        </div>
      ) : null}
      {shown.length ? <button type="button" onClick={download} className="inline-flex min-h-11 items-center gap-2 rounded-lg border border-input px-4 text-sm font-semibold hover:bg-primary-soft"><Download aria-hidden="true" className="size-4" />Download Filtered Transactions as CSV</button> : null}
      </div>

      <section aria-labelledby="last-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="last-h" className="text-xl font-semibold">Last Transaction by Bank</h2>
        <Table head={latest.head} rows={latest.rows} caption="The newest transaction of each bank" />
        <p className="text-sm text-muted-foreground">Transactions with no bank are left out here. If two share a date, the one listed first is shown.</p>
      </section>
    </div>
  )
}

export function TransactionsView({ data, source, onUploaded = () => {} }: { data: TxRow[]; source: Source; onUploaded?: () => void }) { // onUploaded: refetch after any change to the data
  // ?tab=upload opens a section directly (a link you can share or bookmark)
  // A ?tab= link opens that section; otherwise the one you were on (saved), else Details.
  const [tab, setTab] = usePersisted<(typeof TABS)[number]['value']>('tx.tab', TABS.find((t) => t.value === (typeof location === 'undefined' ? null : new URLSearchParams(location.search).get('tab')))?.value ?? 'details', (v) => TABS.some((t) => t.value === v))
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Transactions</h1>
        <SourceNote source={source} />
      </header>
      <CardTabs legend="Transactions section" value={tab} options={[...TABS]} onChange={setTab} />
      {tab === 'details' ? (data.length ? <Details rows={data} onChanged={onUploaded} /> : <p>No transactions yet. Use the Transactions Files Upload section to add your bank files.</p>)
        : tab === 'upload' ? <div className="space-y-8"><SimpleFinPanel onSynced={onUploaded} /><UploadPanel onUploaded={onUploaded} /><BanksPanel onChanged={onUploaded} /><DuplicatesPanel onChanged={onUploaded} /></div>
        : tab === 'prepaid' ? <PrepaidExpenses rows={data} onChanged={onUploaded} />
        : tab === 'shared' ? <SharedExpenses rows={data} categories={[...new Set(data.flatMap((r) => (r.Enhanced_Category ? [r.Enhanced_Category] : [])))].sort()} onChanged={onUploaded} />
        : <CategoriesPanel descriptions={[...new Set(data.map((r) => r.Description))].sort()} onChanged={onUploaded} />}
    </div>
  )
}

export default function TransactionsPage() {
  const [version, setVersion] = useState(0) // a new query string refetches while the page, and the tab you are on, stay put
  return (
    <Live path={`/api/transaction-details?v=${version}`} demo={demo}>
      {(d, s) => <TransactionsView data={d} source={s} onUploaded={() => setVersion((v) => v + 1)} />}
    </Live>
  )
}
