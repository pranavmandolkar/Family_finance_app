import { useState } from 'react'
import { ArrowLeftRight, Download, Tags, Upload } from 'lucide-react'
import { CardTabs } from '@/components/fields'
import { Live, SourceNote, type Source } from '@/lib/api'
import { formatMoney } from '@/lib/money'
import { amountBounds, filterTransactions, lastByBank, options, toCsv, type TxRow } from './compute'
import { demo } from './demo'
import { MultiPick } from './MultiPick'
import { CategoriesPanel } from './CategoriesPanel'
import { BanksPanel } from './BanksPanel'
import { DuplicatesPanel } from './DuplicatesPanel'
import { SimpleFinPanel } from './SimpleFinPanel'
import { UploadPanel } from './UploadPanel'

const PAGE = 100
const TABS = [
  { value: 'details', label: 'Transaction Details', hint: 'Search, filter and export every transaction', icon: ArrowLeftRight },
  { value: 'categories', label: 'Category Management', hint: 'Rules that decide how spending is categorized', icon: Tags },
  { value: 'upload', label: 'Transactions Files Upload', hint: 'Add bank files and review duplicates', icon: Upload },
] as const

const Chip = ({ children }: { children: string | null }) => (children ? <span className="inline-block rounded-full bg-primary-soft px-2.5 py-0.5 text-xs font-semibold text-primary-deep">{children}</span> : <>—</>)

function Table({ rows, caption }: { rows: TxRow[]; caption: string }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead><tr className="border-b border-border text-left">
          {['Date', 'Description', 'Category', 'Enhanced Category', 'Sub-category'].map((h) => <th key={h} className="py-3 pr-3 font-semibold">{h}</th>)}
          <th className="py-3 pr-3 text-right font-semibold">Amount</th><th className="py-3 font-semibold">Bank</th>
        </tr></thead>
        <tbody>{rows.map((r, i) => (
          <tr key={i} className="border-b border-border-soft">
            <td className="tnum py-3 pr-3 whitespace-nowrap text-muted-foreground">{r.Date.slice(0, 10)}</td><td className="py-3 pr-3 font-medium">{r.Description}</td>
            <td className="py-3 pr-3 text-muted-foreground">{r.Category ?? '—'}</td><td className="py-3 pr-3"><Chip>{r.Enhanced_Category}</Chip></td><td className="py-3 pr-3 text-muted-foreground">{r.Sub_Category ?? '—'}</td>
            <td className={`tnum py-3 pr-3 text-right font-semibold ${r.Amount < 0 ? 'text-negative' : ''}`}>{formatMoney(r.Amount)}</td>
            <td className="py-3">{r.Bank ? <span className="inline-block rounded-full bg-border-soft px-2.5 py-0.5 text-xs font-medium text-charcoal">{r.Bank}</span> : '—'}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  )
}

function Details({ rows }: { rows: TxRow[] }) {
  const allBanks = options(rows, 'Bank'), allCats = options(rows, 'Enhanced_Category'), bounds = amountBounds(rows)
  const [banks, setBanks] = useState<(string | null)[] | null>(null) // null = everything, as the app starts
  const [cats, setCats] = useState<(string | null)[] | null>(null)
  const [min, setMin] = useState<string | null>(null)
  const [max, setMax] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [page, setPage] = useState(0)

  const { rows: shown, error } = filterTransactions(rows, {
    banks: banks ?? allBanks, categories: cats ?? allCats, min: min === null || min === '' ? bounds.min : Number(min), max: max === null || max === '' ? bounds.max : Number(max), search,
  })
  const pages = Math.max(1, Math.ceil(shown.length / PAGE))
  const current = Math.min(page, pages - 1)

  function download() {
    const url = URL.createObjectURL(new Blob([toCsv(shown)], { type: 'text/csv' }))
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
      <Table rows={shown.slice(current * PAGE, (current + 1) * PAGE)} caption="Filtered transactions" />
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
        <Table rows={lastByBank(shown)} caption="The newest transaction of each bank" />
        <p className="text-sm text-muted-foreground">Transactions with no bank are left out here. If two share a date, the one listed first is shown.</p>
      </section>
    </div>
  )
}

export function TransactionsView({ data, source, onUploaded = () => {} }: { data: TxRow[]; source: Source; onUploaded?: () => void }) { // onUploaded: refetch after any change to the data
  // ?tab=upload opens a section directly (a link you can share or bookmark)
  const [tab, setTab] = useState<(typeof TABS)[number]['value']>(() => TABS.find((t) => t.value === (typeof location === 'undefined' ? null : new URLSearchParams(location.search).get('tab')))?.value ?? 'details')
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Transactions</h1>
        <SourceNote source={source} />
      </header>
      <CardTabs legend="Transactions section" value={tab} options={[...TABS]} onChange={setTab} />
      {tab === 'details' ? (data.length ? <Details rows={data} /> : <p>No transactions yet. Use the Transactions Files Upload section to add your bank files.</p>)
        : tab === 'upload' ? <div className="space-y-8"><SimpleFinPanel onSynced={onUploaded} /><UploadPanel onUploaded={onUploaded} /><BanksPanel onChanged={onUploaded} /><DuplicatesPanel onChanged={onUploaded} /></div>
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
