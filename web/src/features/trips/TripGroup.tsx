import { useEffect, useState, type FormEvent } from 'react'
import { Plus } from 'lucide-react'
import { DateField } from '@/components/fields'
import { formatMoney } from '@/lib/money'
import { api } from '@/features/transactions/rules'
import { button, input, paid, primary, type Payment, type Repay, type SharedData } from '@/features/transactions/shared'
import { Payments, type Line } from '@/features/transactions/SharedExpenses'
import { CATEGORY_FOR, evenShare, friendNames, groupSums, payers } from './group'
import { KINDS, type Kind } from './kinds'
import type { Trip, TripExpense } from './trips'

export type Act = (method: 'POST' | 'PUT' | 'DELETE', path: string, body: unknown, ok: string) => Promise<boolean>

/** A bill someone else paid for the group. */
export function FriendBill({ trip, names, bill, kind, busy, act, done }: { trip: Trip; names: string[]; bill: TripExpense | null; kind: Kind; busy: boolean; act: Act; done: () => void }) {
  const [form, setForm] = useState({ date: bill?.date ?? trip.start, description: bill?.description ?? '', by: bill?.paid_by ?? '', kind, full: bill?.full == null ? '' : String(bill.full) })
  const [typed, setTyped] = useState<string | null>(bill ? String(bill.amount) : null) // null = follow the head count
  const set = (k: keyof typeof form) => (v: string) => setForm((f) => ({ ...f, [k]: v }))
  const share = typed ?? (Number(form.full) > 0 ? evenShare(Number(form.full), trip.family!, trip.people!).toFixed(2) : '')
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    const [category, sub_category] = bill && form.kind === kind ? [bill.category, bill.sub_category] : CATEGORY_FOR[form.kind] // a category changed elsewhere stays
    const body = { date: form.date, description: form.description, amount: Number(share), total: form.full === '' ? null : Number(form.full), paid_by: form.by, category, sub_category, trip_id: trip.id, kind: form.kind }
    if (await act(bill ? 'PUT' : 'POST', `/api/friend-expenses${bill ? `/${bill.id}` : ''}`, body, `Saved ${form.description.trim()}.`)) done()
  }
  return (
    <form className="space-y-4 rounded-xl border border-border p-4" aria-label="A bill someone else paid" onSubmit={(e) => void submit(e)}>
      <h3 className="text-base font-semibold">{bill ? 'Edit a bill someone else paid' : 'Someone else paid'}</h3>
      <div className="grid gap-3 md:grid-cols-3">
        <DateField label="Date" value={form.date} onChange={set('date')} />
        <label className="block text-sm"><span className="font-semibold">What for</span><input required maxLength={200} value={form.description} onChange={(e) => set('description')(e.target.value)} className={input} /></label>
        <label className="block text-sm"><span className="font-semibold">Type</span><select value={form.kind} onChange={(e) => set('kind')(e.target.value)} className={input}>{KINDS.map((k) => <option key={k}>{k}</option>)}</select></label>
        <label className="block text-sm"><span className="font-semibold">Who paid</span><input required maxLength={100} list="payer-names" value={form.by} onChange={(e) => set('by')(e.target.value)} placeholder="Sam" className={input} /></label>
        <label className="block text-sm"><span className="font-semibold">Full bill</span><input type="number" inputMode="decimal" min={share || '0.01'} step="0.01" value={form.full} onChange={(e) => set('full')(e.target.value)} className={input} aria-describedby="fb-hint" /></label>
        <label className="block text-sm"><span className="font-semibold">Your family&apos;s share</span><input required type="number" inputMode="decimal" min="0.01" step="0.01" value={share} onChange={(e) => setTyped(e.target.value)} className={input} aria-describedby="fb-hint" /></label>
      </div>
      <datalist id="payer-names">{names.map((n) => <option key={n} value={n} />)}</datalist>
      <p id="fb-hint" className="max-w-prose text-xs text-muted-foreground">The share is {trip.family} of {trip.people} people. Change it if the split was different. If you only know your share, for example from Splitwise, leave the full bill empty. Your monthly reports count your share.</p>
      <div className="flex gap-3"><button type="submit" disabled={busy} className={primary}>Save bill</button><button type="button" className={button} onClick={done}>Cancel</button></div>
    </form>
  )
}

function SettleUp({ trip, before, busy, act, done }: { trip: Trip; before: number; busy: boolean; act: Act; done: () => void }) {
  const from = (incoming: boolean): Line[] => trip.payments.filter((p) => p.incoming === incoming).map((p) => ({ ...p, amount: String(p.amount) }))
  const [got, setGot] = useState(() => from(true))
  const [sent, setSent] = useState(() => from(false))
  const [found, setFound] = useState<Payment[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { void api<SharedData>('GET', '/api/shared').then((r) => (r.ok ? setFound(r.data.payments) : setError(r.error))) }, [])
  const body = (l: Line[]): Repay[] => l.map(({ payment_id, date, description, amount }) => ({ payment_id, date, description, amount: Number(amount) }))
  const submit = async (e: FormEvent) => { e.preventDefault(); if (await act('PUT', `/api/trips/${trip.id}/payments`, { incoming: body(got), outgoing: body(sent) }, 'Saved the payments.')) done() }
  if (!found) return error ? <p role="alert" className="text-sm font-semibold text-alert">{error}</p> : <p role="status">Loading…</p>
  return (
    <form className="space-y-6 rounded-xl border border-border p-4" aria-label="Settle up" onSubmit={(e) => void submit(e)}>
      <Payments incoming amountLabel="For this trip" payments={found} value={got} onChange={setGot} refresh={null} />
      <Payments incoming={false} amountLabel="For this trip" payments={found} value={sent} onChange={setSent} refresh={null} />
      <p role="status" className="text-sm"><Balance amount={Math.round((before - paid(got) + paid(sent)) * 100) / 100} /> after these payments.</p>
      <div className="flex gap-3"><button type="submit" disabled={busy} className={primary}>Save payments</button><button type="button" className={button} onClick={done}>Cancel</button></div>
    </form>
  )
}

function Balance({ amount }: { amount: number }) {
  return <b className={amount ? 'text-warning' : 'text-positive'}>{amount > 0 ? `Friends owe you ${formatMoney(amount)}` : amount < 0 ? `You owe friends ${formatMoney(-amount)}` : 'All settled'}</b>
}

/** The household's part of one bill it paid: for the group or not, and how much. */
export function ShareCell({ trip, e, busy, act }: { trip: Trip; e: TripExpense; busy: boolean; act: Act }) {
  const [typed, setTyped] = useState(String(e.amount))
  const full = e.full ?? e.amount
  const put = (share: number | null, ok: string) => act('PUT', '/api/shares', { ids: [e.id], share }, ok)
  const save = () => { if (typed !== '' && Number(typed) !== e.amount) void put(Number(typed), `Your share of ${e.description} is now ${formatMoney(Number(typed))}.`).then((ok) => { if (!ok) setTyped(String(e.amount)) }) }
  return (
    <span className="flex items-center justify-end gap-3">
      <label className="flex min-h-11 items-center gap-2 whitespace-nowrap"><input type="checkbox" disabled={busy} checked={e.shared} className="size-5 accent-primary" onChange={() => {
        if (!e.shared) void put(evenShare(full, trip.family!, trip.people!), `${e.description} is split between ${trip.people} people.`)
        else if (!e.repaid || window.confirm(`Also remove the ${formatMoney(e.repaid)} paid back on ${e.description}?`)) void put(null, `${e.description} counts in full for your family.`)
      }} aria-label={`${e.description}, ${e.date}, was for the group`} />Group</label>
      {e.shared ? <input type="number" inputMode="decimal" min="0" max={full} step="0.01" disabled={busy} value={typed} onChange={(ev) => setTyped(ev.target.value)} onBlur={save} onKeyDown={(ev) => { if (ev.key === 'Enter') save() }} aria-label={`Your share of ${e.description}, ${e.date}`} className="tnum min-h-11 w-28 rounded-lg border border-input bg-card px-2 text-right" /> : <span className="tnum inline-block w-28 text-right">{formatMoney(e.amount)}</span>}
    </span>
  )
}

/** The group's side of a trip: total, balance, bills others paid and payments. */
export function GroupPanel({ trip, list, busy, act }: { trip: Trip; list: TripExpense[]; busy: boolean; act: Act }) {
  const [form, setForm] = useState<'bill' | 'pay' | null>(null)
  const g = groupSums(trip, list), own = list.filter((e) => !e.friend && !e.shared)
  const splitAll = async () => {
    if (!window.confirm(`Split ${own.length} bill${own.length === 1 ? '' : 's'} you paid evenly between ${trip.people} people? Your monthly reports will count only your share. You can untick any of them after.`)) return
    for (let i = 0; i < own.length; i += 40) // the API takes 40 at a time
      if (!(await act('PUT', '/api/shared/bills', { bills: own.slice(i, i + 40).map((e) => ({ id: e.id, share: evenShare(e.full ?? e.amount, trip.family!, trip.people!), repayments: [] })) }, 'Split evenly.'))) return
  }
  return (
    <section aria-label="The whole group" className="space-y-4 rounded-xl bg-primary-soft p-4">
      <p className="text-sm">The group&apos;s shared bills come to <b>{formatMoney(g.full)}</b>, or <b>{formatMoney(g.full / trip.people!)}</b> for each of {trip.people} people.{g.unknown ? ` ${g.unknown} bill${g.unknown === 1 ? ' has' : 's have'} no full amount, so the real total is higher.` : ''}</p>
      {g.full ? <ul aria-label="Who paid up front" className="flex flex-wrap gap-2 text-sm">{payers(list).map((p) => <li key={p.name} className="rounded-full bg-card px-3 py-1"><b>{p.name}</b> paid <span className="tnum font-semibold">{formatMoney(p.total)}</span></li>)}</ul> : null}
      <p role="status" className="text-lg"><Balance amount={g.balance} /></p>
      <p className="max-w-prose text-xs text-muted-foreground">From the bills on this trip and the payments recorded. It should match your Splitwise balance once every bill is in.</p>
      {form ? null : (
        <div className="flex flex-wrap gap-3">
          <button type="button" className={button} onClick={() => setForm('bill')}><Plus aria-hidden="true" className="size-4" />Someone else paid</button>
          <button type="button" className={button} onClick={() => setForm('pay')}>Settle up{trip.payments.length ? ` (${trip.payments.length} payment${trip.payments.length === 1 ? '' : 's'})` : ''}</button>
          {own.length ? <button type="button" disabled={busy} className={button} onClick={() => void splitAll()}>{own.length === 1 ? 'Split your other bill evenly' : `Split your other ${own.length} bills evenly`}</button> : null}
        </div>
      )}
      {form === 'bill' ? <div className="rounded-xl bg-card"><FriendBill trip={trip} names={friendNames(list)} bill={null} kind="Food & drinks" busy={busy} act={act} done={() => setForm(null)} /></div> : null}
      {form === 'pay' ? <div className="rounded-xl bg-card"><SettleUp trip={trip} before={groupSums({ ...trip, payments: [] }, list).balance} busy={busy} act={act} done={() => setForm(null)} /></div> : null}
    </section>
  )
}
