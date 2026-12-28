import { useEffect, useState } from 'react'
import { Select } from '@/components/fields'
import { api } from './rules'
import { bankLines, comboLabel, needsSignFix, type Combo, type Sign } from './banks'
import { Sortable } from '@/components/Sortable'

const NONE = '(none)'

/** The bank/card table with its tools: Merge/Rename a bank, relabel one account, and the sign fix offered for old synced data. */
export function BanksPanel({ onChanged }: { onChanged: () => void }) {
  const [combos, setCombos] = useState<Combo[] | null>(null)
  const [signs, setSigns] = useState<Sign[]>([])
  const [acct, setAcct] = useState(0)
  const [label, setLabel] = useState('')
  const [pick, setPick] = useState(0)
  const [into, setInto] = useState('')
  const [target, setTarget] = useState(NONE)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const [tick, setTick] = useState(0)

  useEffect(() => {
    let live = true
    void api<Sign[]>('GET', '/api/accounts/signs').then((r) => { if (live && r.ok) setSigns(r.data) })
    void api<Combo[]>('GET', '/api/banks').then((r) => { if (!live) return
      if (r.ok) setCombos(r.data); else setMsg({ ok: null, error: r.error })
    })
    return () => { live = false }
  }, [tick])

  if (!combos?.length) return msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : null
  const labelled = combos.filter((c) => c.bank) // rows with no bank cannot be addressed by name
  const source = labelled[Math.min(pick, labelled.length - 1)]
  const banks = [...new Set(labelled.map((c) => c.bank))]
  const accounts = [...new Set(labelled.filter((c) => c.bank === into.trim() && c.account).map((c) => c.account))]
  const chosen = accounts.includes(target) ? target : NONE
  const named = [...new Set(labelled.filter((c) => c.account).map((c) => c.account))]
  const account = named[Math.min(acct, named.length - 1)]

  async function rename() {
    if (!source) return
    setBusy(true)
    const r = await api<{ renamed: number; duplicates: number }>('POST', '/api/banks/rename', {
      bank: source.bank, account: source.account, into: into.trim(), ...(accounts.length && chosen !== NONE ? { intoAccount: chosen } : {}),
    })
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setMsg({ ok: `Renamed "${comboLabel(source)}" to "${into.trim()}"${chosen !== NONE && accounts.length ? ` / ${chosen}` : ''}: ${r.data.renamed} moved, ${r.data.duplicates} duplicate${r.data.duplicates === 1 ? '' : 's'} removed.`, error: null })
    setInto(''); setPick(0); setTick((t) => t + 1); onChanged()
  }

  async function relabel() {
    if (!account) return
    setBusy(true)
    const r = await api<{ renamed: number; duplicates: number }>('POST', '/api/accounts/relabel', { account, bank: label.trim() })
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setMsg({ ok: `Relabelled "${account}" ${label.trim() ? `as "${label.trim()}"` : 'back to its own bank name'}: ${r.data.renamed} moved, ${r.data.duplicates} duplicate${r.data.duplicates === 1 ? '' : 's'} removed.`, error: null })
    setLabel(''); setTick((t) => t + 1); onChanged()
  }

  async function fixSign(name: string) {
    setBusy(true)
    const r = await api<{ flipped: number; duplicates: number }>('POST', '/api/accounts/flip-signs', { account: name })
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setMsg({ ok: `Flipped the sign on ${r.data.flipped} transaction${r.data.flipped === 1 ? '' : 's'} of "${name}"${r.data.duplicates ? `, and removed ${r.data.duplicates} duplicate${r.data.duplicates === 1 ? '' : 's'} it created` : ''}.`, error: null })
    setTick((t) => t + 1); onChanged()
  }

  return (
    <section aria-labelledby="bk-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
      <h2 id="bk-h" className="text-xl font-semibold">Current Credit Cards / Banks</h2>
      <div className="max-h-80 overflow-auto rounded-xl border border-border-soft">
        <Sortable rows={bankLines(combos)} th="px-3 py-2 font-semibold" cols={[['Bank/Card', (l) => l.bank], ['Account', (l) => l.account], ['Transactions', (l) => l.count, 'text-right'], ['Last Transaction', (l) => l.last], ['Source', (l) => l.source]]}>{(sorted, head) => (
          <table className="w-full text-sm">
          <thead className="sticky top-0 bg-card"><tr className="border-b border-border text-left">
            {head}
          </tr></thead>
          <tbody>{sorted.map((l) => (
            <tr key={l.bank + '\u0000' + l.account} className="border-b border-border-soft">
              <td className="px-3 py-2">{l.bank || '—'}</td><td className="px-3 py-2">{l.account || '—'}</td>
              <td className="tnum px-3 py-2 text-right">{l.count}</td><td className="px-3 py-2">{l.last}</td><td className="px-3 py-2">{l.source}</td>
            </tr>
          ))}</tbody>
        </table>
        )}</Sortable>
      </div>

      {signs.filter(needsSignFix).map((x) => (
        <div key={x.account} className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-warning/40 bg-warning/10 p-4 text-sm">
          <p className="max-w-prose"><b>{x.account}</b>: {x.negative} of {x.negative + x.positive} transactions are negative. That looks like data synced before the sign fix, and it hides real expenses from the reports. Only the negative spending rows are flipped; payments and credits are left alone.</p>
          <button type="button" disabled={busy} onClick={() => void fixSign(x.account)} className="min-h-11 rounded-lg border border-input bg-card px-4 font-semibold hover:bg-primary-soft disabled:opacity-50">Fix signs</button>
        </div>
      ))}

      <details className="rounded-xl border border-border px-4 py-1">
        <summary className="min-h-11 cursor-pointer text-sm font-semibold">Merge/Rename Bank Label (avoid duplicate transactions)</summary>
        <div className="mt-3 space-y-4">
          <p className="max-w-prose text-sm">One bank label (say "Capital One") can cover several real accounts: a manual upload, one card's sync, another card's rows. Pick the exact bank and account to rename so only that one moves. Renaming drops rows that become exact duplicates of ones already under the new name. A rename of a whole bank is remembered, so later uploads and syncs use the new name too. This cannot be undone, but renaming back restores the label.</p>
          <div className="grid max-w-xl gap-4 sm:grid-cols-2">
            <Select label="Rename this Bank/Card + Account" value={Math.min(pick, labelled.length - 1)} options={labelled.map((c, i) => ({ value: i, label: comboLabel(c) }))} onChange={setPick} />
            <label className="block text-sm">
              <span className="font-semibold">Into this Bank name (pick one or type a new one)</span>
              <input list="bank-names" value={into} onChange={(e) => setInto(e.target.value)} className="mt-1 block min-h-11 w-full rounded-lg border border-input bg-card px-3" />
              <datalist id="bank-names">{banks.map((b) => <option key={b} value={b} />)}</datalist>
            </label>
            {accounts.length ? <Select label={`Assign to this account on "${into.trim()}" (optional)`} value={chosen} options={[NONE, ...accounts].map((a) => ({ value: a, label: a }))} onChange={setTarget} /> : null}
          </div>
          <button type="button" disabled={busy || !into.trim() || into.trim() === source?.bank} onClick={() => void rename()}
            className="min-h-11 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-foreground hover:bg-primary-press disabled:opacity-50">
            {busy ? 'Renaming…' : 'Merge/Rename'}
          </button>
        </div>
      </details>

      {named.length ? (
        <details className="rounded-xl border border-border px-4 py-1">
          <summary className="min-h-11 cursor-pointer text-sm font-semibold">Relabel one account's bank</summary>
          <div className="mt-3 space-y-4">
            <p className="max-w-prose text-sm">Gives one synced account its own bank label, matched by the account's name, so the bank name SimpleFIN reports (which can change between syncs) no longer matters. The label is kept for future syncs and its Net Worth entry follows. Leave the label empty to go back to the name SimpleFIN reports.</p>
            <div className="grid max-w-xl gap-4 sm:grid-cols-2">
              <Select label="Account" value={Math.min(acct, named.length - 1)} options={named.map((a, i) => ({ value: i, label: a }))} onChange={setAcct} />
              <label className="block text-sm">
                <span className="font-semibold">Bank label</span>
                <input list="bank-names" value={label} onChange={(e) => setLabel(e.target.value)} placeholder="SimpleFIN's own name" className="mt-1 block min-h-11 w-full rounded-lg border border-input bg-card px-3" />
              </label>
            </div>
            <button type="button" disabled={busy} onClick={() => void relabel()} className="min-h-11 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-foreground hover:bg-primary-press disabled:opacity-50">{busy ? 'Working…' : 'Relabel'}</button>
          </div>
        </details>
      ) : null}
      {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : <p role="status" className="text-sm">{msg.ok}</p>}
    </section>
  )
}
