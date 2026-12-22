import { Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Select } from '@/components/fields'
import { formatMoney } from '@/lib/money'
import type { Acct } from '@/features/transactions/routing'
import { api } from '@/features/transactions/rules'

export type DepositRule = { id: number; person: string; simplefin_account_id: string; pattern: string; shift_days: number; problem: string | null; deposits: { date: string; description: string; amount: number }[] }
const field = 'mt-1 block min-h-11 w-full rounded-sm border border-input bg-card px-3'

export function RuleList({ rules, accounts, onDelete }: { rules: DepositRule[]; accounts: Acct[]; onDelete: (r: DepositRule) => void }) {
  if (!rules.length) return <p className="text-sm text-muted-foreground">None yet. Income comes from the manual entries above.</p>
  return (
    <ul className="space-y-3">
      {rules.map((r) => (
        <li key={r.id} className="rounded-xl border border-border-soft p-4 text-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p><b>{r.person}</b>: “{r.pattern}” in {accounts.find((a) => a.id === r.simplefin_account_id)?.name ?? 'an account SimpleFIN no longer reports'}{r.shift_days ? `, ${r.shift_days} days before payday` : ''}</p>
            <button type="button" className="inline-flex min-h-11 items-center gap-1.5 rounded-lg px-3 font-semibold text-alert hover:bg-alert/10" aria-label={`Delete rule ${r.pattern} for ${r.person}`} onClick={() => onDelete(r)}><Trash2 aria-hidden="true" className="size-4" />Delete</button>
          </div>
          {r.problem ? <p className="font-semibold text-alert">{r.problem}</p> : null}
          {r.deposits.length ? (
            <details>
              <summary className="min-h-11 cursor-pointer content-center text-muted-foreground">{r.deposits.length} deposits, latest {formatMoney(r.deposits[0]!.amount)} on {r.deposits[0]!.date}</summary>
              <ul className="space-y-1">{r.deposits.map((d, i) => <li key={i}><span className="tnum">{d.date} {formatMoney(d.amount)}</span> {d.description}</li>)}</ul>
            </details>
          ) : null}
        </li>
      ))}
    </ul>
  )
}

/** Paychecks read from the bank feed. Hidden when no bank is linked. */
export function DepositRules({ persons }: { persons: string[] }) {
  const [accts, setAccts] = useState<Acct[]>([])
  const [rules, setRules] = useState<DepositRule[]>([])
  const [account, setAccount] = useState('')
  const [person, setPerson] = useState('')
  const [pattern, setPattern] = useState('')
  const [shift, setShift] = useState('0')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function refresh() {
    const r = await api<DepositRule[]>('GET', '/api/income-rules')
    if (r.ok) setRules(r.data); else setError(r.error)
  }
  useEffect(() => {
    void api<Acct[]>('GET', '/api/simplefin/accounts').then((r) => { if (r.ok) setAccts(r.data) })
    void refresh()
  }, [])
  if (!accts.length) return null

  async function add(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true); setError(null)
    const r = await api('POST', '/api/income-rules', { person, simplefin_account_id: account, pattern, shift_days: Number(shift) })
    setBusy(false)
    if (!r.ok) return setError(r.error)
    setPattern(''); setShift('0')
    await refresh()
  }
  async function remove(r: DepositRule) {
    if (!window.confirm(`Delete the rule “${r.pattern}” for ${r.person} and its ${r.deposits.length} saved deposits? Those months go back to the manual entry.`)) return
    const res = await api('DELETE', `/api/income-rules/${r.id}`)
    if (!res.ok) return setError(res.error)
    await refresh()
  }

  const pick = (label: string, xs: { value: string; label: string }[]) => [{ value: '', label }, ...xs]
  return (
    <section aria-labelledby="deposits-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
      <div>
        <h2 id="deposits-h" className="text-xl font-semibold">Income from bank deposits</h2>
        <p className="mt-1 max-w-prose text-sm text-muted-foreground">Completed months use the paychecks that actually arrived. The current month, and any month where a paycheck looks missing, use the manual entry. Add one rule for each part of a split paycheck.</p>
      </div>
      <RuleList rules={rules} accounts={accts} onDelete={remove} />
      <form onSubmit={add} className="grid max-w-xl gap-4 sm:grid-cols-2">
        <Select label="Person" value={person} onChange={setPerson} options={pick('Choose…', [...new Set(persons)].map((p) => ({ value: p, label: p })))} />
        <Select label="Account" value={account} onChange={setAccount} options={pick('Choose…', accts.filter((a) => !a.stale).map((a) => ({ value: a.id, label: `${a.name} (${a.org})` })))} />
        <label className="block text-sm"><span className="font-semibold">Deposit description contains</span>
          <input type="text" required minLength={3} maxLength={200} value={pattern} onChange={(e) => setPattern(e.target.value)} className={field} /></label>
        <label className="block text-sm"><span className="font-semibold">Days it arrives before payday</span>
          <input type="number" required min="0" max="7" step="1" value={shift} onChange={(e) => setShift(e.target.value)} className={field} /></label>
        <button type="submit" disabled={busy || !person || !account} className="min-h-11 rounded-sm bg-primary px-5 text-sm font-semibold text-primary-foreground disabled:opacity-60">{busy ? 'Checking the bank feed…' : 'Add deposit rule'}</button>
        {error ? <p role="alert" className="text-sm font-semibold text-alert sm:col-span-2">{error}</p> : null}
      </form>
    </section>
  )
}
