import { Trash2 } from 'lucide-react'
import { useEffect, useState, type FormEvent } from 'react'
import { Segmented, Select } from '@/components/fields'
import { formatMoney } from '@/lib/money'
import type { Acct } from '@/features/transactions/routing'
import { api } from '@/features/transactions/rules'
import { button, input, primary } from '@/features/transactions/shared'

type Pay = { date: string; description: string; amount: number }
type Rule = { id: number; simplefin_account_id: string; pattern: string; category: string; problem: string | null; payments: (Pay & { counted: boolean })[] }
type Found = { account: string; name: string; pattern: string; payments: Pay[] }
const KINDS = [{ value: 'Rent', label: 'Rent' }, { value: 'Mortgage', label: 'Mortgage' }] as const

/** Rent and mortgage payments read from checking accounts. Hidden when no bank is linked. */
export function HousingBills() {
  const [accts, setAccts] = useState<Acct[]>([])
  const [rules, setRules] = useState<Rule[]>([])
  const [kind, setKind] = useState<'Rent' | 'Mortgage'>('Rent')
  const [account, setAccount] = useState('')
  const [search, setSearch] = useState('')
  const [found, setFound] = useState<Found[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const refresh = () => api<Rule[]>('GET', '/api/bill-rules').then((r) => { if (r.ok) setRules(r.data); else setMsg({ ok: null, error: r.error }) })
  useEffect(() => {
    void api<Acct[]>('GET', '/api/simplefin/accounts').then((r) => { if (r.ok) setAccts(r.data) })
    void refresh()
  }, [])
  if (!accts.length) return null

  async function send<T>(method: 'POST' | 'DELETE', path: string, body: unknown): Promise<T | null> {
    setBusy(true); setMsg({ ok: null, error: null })
    const r = await api<T>(method, path, body)
    setBusy(false)
    if (!r.ok) { setMsg({ ok: null, error: r.error }); return null }
    return r.data
  }
  const find = async (e: FormEvent) => { e.preventDefault(); setFound(null); setFound(await send<Found[]>('POST', '/api/bill-rules/find', { account, search })) }
  async function add(f: Found) {
    const r = await send<{ matched: number }>('POST', '/api/bill-rules', { simplefin_account_id: f.account, pattern: f.pattern, kind })
    if (!r) return
    setFound(null); setSearch(''); setMsg({ ok: `Added ${r.matched} payment${r.matched === 1 ? '' : 's'} as ${kind}. New ones are added by each sync.`, error: null }); await refresh()
  }
  async function remove(r: Rule) {
    if (!window.confirm(`Delete the rule “${r.pattern}”? Reports stop counting its ${r.payments.length} saved payments.`)) return
    if (await send('DELETE', `/api/bill-rules/${r.id}`, undefined)) await refresh()
  }
  return (
    <section aria-labelledby="housing-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
      <div>
        <h2 id="housing-h" className="text-xl font-semibold">Rent and mortgage from checking</h2>
        <p className="mt-1 max-w-prose text-sm text-muted-foreground">Counts payments that leave a checking account directly. Nothing else from that account is counted. If the same payment is already in your transactions, for example from a card file you uploaded, it is not counted again.</p>
      </div>
      {rules.length ? (
        <ul className="space-y-3">{rules.map((r) => (
          <li key={r.id} className="rounded-xl border border-border-soft p-4 text-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p><b>{r.category}</b>: “{r.pattern}” in {accts.find((a) => a.id === r.simplefin_account_id)?.name ?? 'an account SimpleFIN no longer reports'}</p>
              <button type="button" disabled={busy} className="inline-flex min-h-11 items-center gap-1.5 rounded-lg px-3 font-semibold text-alert hover:bg-alert/10" aria-label={`Delete rule ${r.pattern}`} onClick={() => void remove(r)}><Trash2 aria-hidden="true" className="size-4" />Delete</button>
            </div>
            {r.problem ? <p className="font-semibold text-alert">{r.problem}</p> : null}
            <ul className="mt-2 space-y-1">{r.payments.map((p, i) => <li key={i}><span className="tnum">{p.date} {formatMoney(p.amount)}</span> <span className="text-muted-foreground">{p.counted ? 'counted' : 'already in your transactions, not counted again'}</span></li>)}</ul>
          </li>
        ))}</ul>
      ) : null}
      <Segmented legend="Type of payment" value={kind} options={[...KINDS]} onChange={setKind} />
      <form onSubmit={(e) => void find(e)} className="flex flex-wrap items-end gap-3">
        <Select label="Account it is paid from" value={account} onChange={(v) => { setAccount(v); setFound(null) }} options={[{ value: '', label: 'Choose…' }, ...accts.filter((a) => !a.stale && !a.transactions).map((a) => ({ value: a.id, label: `${a.name} (${a.org})` }))]} />
        <label className="block w-full max-w-md text-sm"><span className="font-semibold">Words in the bank&apos;s description (optional)</span>
          <input type="search" maxLength={200} value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Leave empty to look for likely ones" className={input} /></label>
        <button type="submit" disabled={busy || !account} className={primary}>{busy ? 'Checking the bank feed…' : 'Find my payment'}</button>
      </form>
      {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : msg.ok ? <p role="status" className="text-sm font-semibold">{msg.ok}</p> : null}
      {found && !found.length ? <p role="status" className="text-sm">Nothing found in this account in the last 90 days. Try another account, or a word from your bank statement.</p> : null}
      {found?.length ? <>
        <p className="text-sm">Pick your {kind.toLowerCase()} payment. Do not pick a payment that pays off a credit card, because the card&apos;s purchases are already counted.</p>
        <ul className="space-y-3">{found.map((f) => (
          <li key={`${f.account} ${f.pattern}`} className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border-soft p-4 text-sm">
            <div><p><b>{f.pattern}</b> <span className="text-muted-foreground">{f.name}</span></p><p className="tnum text-muted-foreground">{f.payments.slice(0, 4).map((p) => `${p.date} ${formatMoney(p.amount)}`).join(', ')}{f.payments.length > 4 ? ` and ${f.payments.length - 4} more` : ''}</p></div>
            <button type="button" disabled={busy} className={button} aria-label={`Count ${f.pattern} as ${kind}`} onClick={() => void add(f)}>Count as {kind.toLowerCase()}</button>
          </li>
        ))}</ul>
      </> : null}
    </section>
  )
}
