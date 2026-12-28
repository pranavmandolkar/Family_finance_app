import { useEffect, useState, type ReactNode } from 'react'
import { Select } from '@/components/fields'
import { formatMoney } from '@/lib/money'
import { api } from '../transactions/rules'
import { accountLabel, lastEntered, monthLabel, savedBalance, sourceLabel, thisMonth, type Acct, type Lists, type Manage } from './manage'
import { Sortable } from '@/components/Sortable'

const input = 'mt-1 block min-h-11 w-full rounded-lg border border-input bg-card px-3'
const primary = 'min-h-11 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-foreground hover:bg-primary-press disabled:opacity-50'
const plain = 'min-h-11 rounded-lg border border-input bg-card px-4 text-sm font-semibold hover:bg-primary-soft disabled:opacity-50'
const card = 'space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card'

type Act = (method: 'POST' | 'PUT' | 'DELETE', path: string, body: unknown, done: string) => Promise<boolean>

/** A destructive button that asks first, naming what will go. */
export function Danger({ label, ask, onConfirm, busy }: { label: string; ask: ReactNode; onConfirm: () => void; busy: boolean }) {
  const [armed, setArmed] = useState(false)
  if (!armed) return <button type="button" onClick={() => setArmed(true)} className="min-h-11 rounded-lg px-3 text-sm font-semibold text-alert hover:bg-alert/10">{label}…</button>
  return (
    <div role="group" aria-label={`Confirm: ${label}`} className="space-y-2 rounded-xl border border-alert/40 bg-card p-3 text-sm">
      <p className="font-semibold">{ask}</p>
      <div className="flex gap-3">
        <button type="button" disabled={busy} onClick={() => { setArmed(false); onConfirm() }} className="min-h-11 rounded-lg bg-alert px-4 font-semibold text-white disabled:opacity-50">{label}</button>
        <button type="button" onClick={() => setArmed(false)} className={plain}>Cancel</button>
      </div>
    </div>
  )
}

/** The four account fields with their suggestions. The bank, name and owner are needed; the type is optional. */
function AccountForm({ start, submit, busy, label }: { start: Pick<Acct, 'bank_name' | 'account_type' | 'account_name' | 'owner'>; submit: (v: typeof start) => void | Promise<void>; busy: boolean; label: string }) {
  const [v, setV] = useState(start)
  const set = (k: keyof typeof v) => (e: { target: { value: string } }) => setV({ ...v, [k]: e.target.value })
  const ok = v.bank_name.trim() && v.account_name.trim() && v.owner.trim()
  return (
    <form onSubmit={(e) => { e.preventDefault(); if (ok) submit(v) }} className="space-y-4">
      <div className="grid max-w-2xl gap-4 sm:grid-cols-2">
        <label className="block text-sm"><span className="font-semibold">Bank Name</span><input list="nw-banks" value={v.bank_name} onChange={set('bank_name')} className={input} /></label>
        <label className="block text-sm"><span className="font-semibold">Account Type</span><input list="nw-types" value={v.account_type} onChange={set('account_type')} className={input} /></label>
        <label className="block text-sm"><span className="font-semibold">Account Name</span><input value={v.account_name} onChange={set('account_name')} className={input} /></label>
        <label className="block text-sm"><span className="font-semibold">Owner</span><input list="nw-owners" value={v.owner} onChange={set('owner')} className={input} /></label>
      </div>
      <button type="submit" disabled={busy || !ok} className={primary}>{label}</button>
    </form>
  )
}

function FieldList({ title, field, values, act, busy }: { title: string; field: keyof Lists; values: string[]; act: Act; busy: boolean }) {
  const [add, setAdd] = useState('')
  const [pick, setPick] = useState(values[0] ?? '')
  const [to, setTo] = useState('')
  const sorted = [...values].sort()
  const current = sorted.includes(pick) ? pick : sorted[0] ?? ''
  return (
    <div className="space-y-3 text-sm">
      <p className="font-semibold">{title}</p>
      <p>{sorted.length ? sorted.join(', ') : <i>None yet</i>}</p>
      <label className="block"><span className="font-semibold">New {title.toLowerCase().replace(/s$/, '')}</span><input value={add} onChange={(e) => setAdd(e.target.value)} className={input} /></label>
      <button type="button" disabled={busy || !add.trim()} onClick={async () => { if (await act('POST', '/api/net-worth/fields', { field, value: add }, `Added "${add.trim()}".`)) setAdd('') }} className={plain}>Add</button>
      {sorted.length ? (
        <>
          <Select label="Edit or delete an existing one" value={current} options={sorted.map((x) => ({ value: x, label: x }))} onChange={(v) => { setPick(v); setTo('') }} />
          <label className="block"><span className="font-semibold">Rename to</span><input value={to || current} onChange={(e) => setTo(e.target.value)} className={input} /></label>
          <div className="flex flex-wrap gap-3">
            <button type="button" disabled={busy || !(to || current).trim() || (to || current) === current} onClick={async () => { if (await act('PUT', '/api/net-worth/fields', { field, from: current, to }, `Renamed "${current}" to "${to.trim()}". Accounts that used it follow.`)) setTo('') }} className={plain}>Rename</button>
            <Danger label="Delete" busy={busy} ask={`Remove "${current}" from the choices? Accounts that already have it keep it.`} onConfirm={() => void act('DELETE', `/api/net-worth/fields?field=${field}&value=${encodeURIComponent(current)}`, undefined, `Removed "${current}".`)} />
          </div>
        </>
      ) : null}
    </div>
  )
}

/** Add and edit accounts, enter monthly balances, merge duplicates and manage the dropdown choices. Everything saves to the API at once. */
export function ManagePanel({ onChanged }: { onChanged: () => void }) {
  const [data, setData] = useState<Manage | null>(null)
  const [tick, setTick] = useState(0)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const [sel, setSel] = useState(0)
  const [keep, setKeep] = useState(0)
  const [drop, setDrop] = useState(0)
  const [acct, setAcct] = useState(0)
  const [month, setMonth] = useState(thisMonth())
  const [typed, setTyped] = useState<string | null>(null)
  const [addKey, setAddKey] = useState(0) // a new key empties the Add form after an account is added

  useEffect(() => {
    let live = true
    void api<Manage>('GET', '/api/net-worth/manage').then((r) => { if (!live) return; if (r.ok) setData(r.data); else setMsg({ ok: null, error: r.error }) })
    return () => { live = false }
  }, [tick])

  if (!data) return msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : <p role="status">Loading…</p>
  const { accounts, balances, fields } = data

  const act: Act = async (method, path, body, done) => {
    setBusy(true)
    const r = await api(method, path, body)
    setBusy(false)
    if (!r.ok) { setMsg({ ok: null, error: r.error }); return false }
    setMsg({ ok: done, error: null }); setTick((t) => t + 1); onChanged()
    return true
  }
  const at = (i: number) => accounts[Math.min(i, accounts.length - 1)]
  const chosen = at(sel), keepA = at(keep), dropOptions = accounts.filter((a) => a.id !== keepA?.id), dropA = dropOptions[Math.min(drop, dropOptions.length - 1)]
  const balAcct = at(acct)
  const saved = balAcct ? savedBalance(balances, balAcct.id, month) : null
  const shown = typed ?? (saved === null ? '0' : String(saved))
  const labels = new Map(accounts.map((a) => [a.id, accountLabel(a)]))

  return (
    <div className="space-y-8">
      <datalist id="nw-banks">{fields.bank_names.map((x) => <option key={x} value={x} />)}</datalist>
      <datalist id="nw-types">{fields.account_types.map((x) => <option key={x} value={x} />)}</datalist>
      <datalist id="nw-owners">{fields.owners.map((x) => <option key={x} value={x} />)}</datalist>
      {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : msg.ok ? <p role="status" className="text-sm font-semibold">{msg.ok}</p> : null}

      <section aria-labelledby="acc-h" className={card}>
        <h2 id="acc-h" className="text-xl font-semibold">Accounts</h2>
        {accounts.length ? (
          <>
            <div className="max-h-96 overflow-auto rounded-xl border border-border-soft">
              <Sortable rows={accounts} th="px-3 py-2 font-semibold" cols={[['Bank Name', (a) => a.bank_name], ['Account Type', (a) => a.account_type], ['Account Name', (a) => a.account_name], ['Owner', (a) => a.owner], ['Source', sourceLabel], ['Last Balance Entered', (a) => a.last_month], ['Last Balance Amount', (a) => a.last_balance, 'text-right']]}>{(sorted, head) => (
                <table className="w-full text-sm">
                <thead className="sticky top-0 bg-card"><tr className="border-b border-border text-left">
                  {head}
                </tr></thead>
                <tbody>{sorted.map((a) => (
                  <tr key={a.id} className="border-b border-border-soft">
                    <td className="px-3 py-2">{a.bank_name}</td><td className="px-3 py-2">{a.account_type || '—'}</td><td className="px-3 py-2">{a.account_name}</td><td className="px-3 py-2">{a.owner || '—'}</td>
                    <td className="px-3 py-2">{sourceLabel(a)}</td><td className="px-3 py-2">{lastEntered(a)}</td><td className="tnum px-3 py-2 text-right">{a.last_balance === null ? '—' : formatMoney(a.last_balance)}</td>
                  </tr>
                ))}</tbody>
              </table>
              )}</Sortable>
            </div>
            <Select label="Select account to edit or delete" value={Math.min(sel, accounts.length - 1)} options={accounts.map((a, i) => ({ value: i, label: accountLabel(a) }))} onChange={setSel} />
            {chosen ? (
              <details className="rounded-xl border border-border px-4 py-1">
                <summary className="min-h-11 cursor-pointer text-sm font-semibold">Edit Account</summary>
                <div className="mt-3 space-y-4">
                  <AccountForm key={chosen.id} start={chosen} busy={busy} label="Save Changes" submit={(v) => void act('PUT', `/api/net-worth/accounts/${chosen.id}`, v, `Updated account: ${v.account_name.trim()}.`)} />
                </div>
              </details>
            ) : null}
            {chosen ? <Danger label="Delete Account" busy={busy} ask={`Delete ${accountLabel(chosen)} and all of its balances? This cannot be undone.${chosen.source === 'simplefin' ? ' It is synced from SimpleFIN and will come back at the next sync unless you turn its Net Worth switch off.' : ''}`}
              onConfirm={() => void act('DELETE', `/api/net-worth/accounts/${chosen.id}`, undefined, 'Account deleted.')} /> : null}
          </>
        ) : <p className="text-sm">No accounts yet. Add one below.</p>}

        {accounts.length >= 2 && keepA && dropA ? (
          <details className="rounded-xl border border-border px-4 py-1">
            <summary className="min-h-11 cursor-pointer text-sm font-semibold">Merge Duplicate Account</summary>
            <div className="mt-3 space-y-4">
              <p className="max-w-prose text-sm">Use this when one real account shows up twice (a manual entry and its synced twin). Balance history moves to the account you keep. For a month on both sides the SimpleFIN value wins. If the two have transactions under different bank labels, those are merged and deduped too.</p>
              <div className="grid max-w-2xl gap-4 sm:grid-cols-2">
                <Select label="Keep this account" value={Math.min(keep, accounts.length - 1)} options={accounts.map((a, i) => ({ value: i, label: accountLabel(a) }))} onChange={(v) => { setKeep(v); setDrop(0) }} />
                <Select label="Merge away this duplicate" value={Math.min(drop, dropOptions.length - 1)} options={dropOptions.map((a, i) => ({ value: i, label: accountLabel(a) }))} onChange={setDrop} />
              </div>
              <Danger label="Merge Accounts" busy={busy} ask={`Merge ${accountLabel(dropA)} into ${accountLabel(keepA)}? The first account is removed. This cannot be undone.`}
                onConfirm={() => void act('POST', '/api/net-worth/accounts/merge', { keep: keepA.id, remove: dropA.id }, 'Accounts merged.')} />
            </div>
          </details>
        ) : null}

        <div className="space-y-3 border-t border-border-soft pt-4">
          <h3 className="font-semibold">Add Account</h3>
          <AccountForm key={addKey} start={{ bank_name: '', account_type: '', account_name: '', owner: '' }} busy={busy} label="Add Account" submit={async (v) => { if (await act('POST', '/api/net-worth/accounts', v, `Added account: ${v.account_name.trim()}.`)) setAddKey((k) => k + 1) }} />
        </div>
      </section>

      <section aria-labelledby="bal-h" className={card}>
        <h2 id="bal-h" className="text-xl font-semibold">Monthly Balances</h2>
        {!balAcct ? <p className="text-sm">Add an account above before entering balances.</p> : (
          <>
            <div className="grid max-w-2xl gap-4 sm:grid-cols-3">
              <label className="block text-sm"><span className="font-semibold">Month</span><input type="month" value={month} onChange={(e) => { setMonth(e.target.value); setTyped(null) }} className={input} /></label>
              <Select label="Account" value={Math.min(acct, accounts.length - 1)} options={accounts.map((a, i) => ({ value: i, label: accountLabel(a) }))} onChange={(v) => { setAcct(v); setTyped(null) }} />
              <label className="block text-sm"><span className="font-semibold">Balance</span><input type="number" step="0.01" value={shown} onChange={(e) => setTyped(e.target.value)} className={input} /></label>
            </div>
            <p className="text-xs text-muted-foreground">A loan or card balance you owe can be entered as a negative number.</p>
            <button type="button" disabled={busy || !month || shown.trim() === '' || !Number.isFinite(Number(shown))} className={primary}
              onClick={async () => { if (await act('PUT', '/api/net-worth/balances', { account_id: balAcct.id, month, balance: Number(shown) }, `Saved the balance for ${accountLabel(balAcct)}, ${monthLabel(`${month}-01`)}.`)) setTyped(null) }}>Save Balance</button>
            {balances.length ? (
              <details className="rounded-xl border border-border px-4 py-1">
                <summary className="min-h-11 cursor-pointer text-sm font-semibold">All Balances ({balances.length})</summary>
                <div className="mt-2 max-h-96 overflow-auto">
                  <Sortable rows={[...balances].reverse()} th="px-3 py-2 font-semibold" cols={[['Month', (b) => b.month], ['Account', (b) => labels.get(b.account_id) ?? b.account_id], ['Balance', (b) => b.balance, 'text-right']]}>{(sorted, head) => (
                    <table className="w-full text-sm">
                    <thead className="sticky top-0 bg-card"><tr className="border-b border-border text-left">{head}</tr></thead>
                    <tbody>{sorted.map((b) => <tr key={b.id} className="border-b border-border-soft"><td className="px-3 py-2">{monthLabel(b.month)}</td><td className="px-3 py-2">{labels.get(b.account_id) ?? b.account_id}</td><td className="tnum px-3 py-2 text-right">{formatMoney(b.balance)}</td></tr>)}</tbody>
                  </table>
                  )}</Sortable>
                </div>
              </details>
            ) : null}
          </>
        )}
      </section>

      <details className="rounded-xl border border-border px-4 py-1">
        <summary className="min-h-11 cursor-pointer text-sm font-semibold">Manage Dropdown Values</summary>
        <div className="mt-3 grid gap-8 md:grid-cols-3">
          <FieldList title="Bank Names" field="bank_names" values={fields.bank_names} act={act} busy={busy} />
          <FieldList title="Account Types" field="account_types" values={fields.account_types} act={act} busy={busy} />
          <FieldList title="Owners" field="owners" values={fields.owners} act={act} busy={busy} />
        </div>
      </details>
    </div>
  )
}
