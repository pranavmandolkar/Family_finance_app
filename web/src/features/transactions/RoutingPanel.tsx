import { useEffect, useState } from 'react'
import { api } from './rules'
import { changes, removals, type Acct, type Draft } from './routing'

type Saved = { sync: { ok: boolean; error?: string } }

/** Where each synced account shows up: Net Worth, Transactions, and the bank label its transactions carry. Saved together, then a sync runs. */
export function RoutingPanel({ onSaved }: { onSaved: () => void }) {
  const [accts, setAccts] = useState<Acct[] | null>(null)
  const [drafts, setDrafts] = useState<Record<string, Draft>>({})
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const [tick, setTick] = useState(0)

  useEffect(() => {
    let live = true
    void api<Acct[]>('GET', '/api/simplefin/accounts').then((r) => {
      if (!live || !r.ok) return
      setAccts(r.data)
      setDrafts(Object.fromEntries(r.data.map((a) => [a.id, { net_worth: a.net_worth, transactions: a.transactions, custom_bank: a.custom_bank }])))
    })
    return () => { live = false }
  }, [tick])

  if (!accts?.length) return null
  const edit = (id: string, patch: Partial<Draft>) => setDrafts({ ...drafts, [id]: { ...drafts[id]!, ...patch } })
  const todo = changes(accts, drafts), gone = removals(accts, drafts)

  async function save() {
    setBusy(true)
    const r = await api<Saved>('PUT', '/api/simplefin/routing', { changes: todo })
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setMsg(r.data.sync.ok ? { ok: 'Saved, and synced. The tables are refreshed.', error: null } : { ok: null, error: `Saved, but the sync that follows failed: ${r.data.sync.error ?? 'unknown error'} Turning something on fills in at the next sync.` })
    setTick((t) => t + 1); onSaved()
  }

  return (
    <details className="rounded-xl border border-border px-4 py-1">
      <summary className="min-h-11 cursor-pointer text-sm font-semibold">Where each account shows up</summary>
      <div className="mt-3 space-y-4">
        <p className="max-w-prose text-sm">One connection can include several accounts (checking, savings, card, 401k). Choose where each one appears: turn Transactions off for a 401k, or Net Worth off for a card you only track by spending. A bank label keeps two cards at one bank apart; leave it empty to use the name SimpleFIN reports.</p>
        <ul className="space-y-3">
          {accts.map((a) => {
            const d = drafts[a.id]!
            return (
              <li key={a.id} className="grid items-center gap-3 rounded-xl border border-border-soft p-3 text-sm md:grid-cols-[2fr_2fr_auto_auto]">
                <span><b>{a.org}</b>: {a.name}{a.stale ? <span className="ml-2 text-xs text-muted-foreground">(no longer reported)</span> : null}</span>
                <label className="block">
                  <span className="sr-only">Bank label for {a.name}</span>
                  <input value={d.custom_bank} placeholder={a.org} onChange={(e) => edit(a.id, { custom_bank: e.target.value })} className="block min-h-11 w-full rounded-lg border border-input bg-card px-3" />
                </label>
                <label className="flex min-h-11 items-center gap-2"><input type="checkbox" checked={d.net_worth} onChange={(e) => edit(a.id, { net_worth: e.target.checked })} className="size-5 accent-primary" />Net Worth</label>
                <label className="flex min-h-11 items-center gap-2"><input type="checkbox" checked={d.transactions} onChange={(e) => edit(a.id, { transactions: e.target.checked })} className="size-5 accent-primary" />Transactions</label>
              </li>
            )
          })}
        </ul>
        {gone.length ? <div role="status" className="rounded-xl border border-alert/40 bg-alert/10 p-3 text-sm"><b>Saving deletes now:</b><ul className="list-disc pl-6">{gone.map((g) => <li key={g}>{g}</li>)}</ul></div> : null}
        <button type="button" disabled={busy || !todo.length} onClick={() => void save()} className="min-h-11 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-foreground hover:bg-primary-press disabled:opacity-50">{busy ? 'Saving…' : 'Save changes'}</button>
        {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : <p role="status" className="text-sm">{msg.ok}</p>}
      </div>
    </details>
  )
}
