import { useState, type FormEvent } from 'react'
import { CalendarDays, Pencil, Plus, Receipt, Trash2, Wallet } from 'lucide-react'
import { DateField } from '@/components/fields'
import { Kpi } from '@/components/Kpi'
import { RankBars } from '@/components/RankBars'
import { Sortable } from '@/components/Sortable'
import { Live, SourceNote, type Source } from '@/lib/api'
import { formatMoney } from '@/lib/money'
import { api } from '@/features/transactions/rules'
import { button, input, primary } from '@/features/transactions/shared'
import { Finder } from '@/features/transactions/SharedExpenses'
import { demo } from './demo'
import { kindOf, KINDS, type Kind } from './kinds'
import { bookedEarlier, during, LATE_DAYS, totals, type Trip, type TripData, type TripExpense } from './trips'

const card = 'rounded-2xl border border-border bg-card p-6 shadow-card'
type Body = Omit<Trip, 'id'> & { expenses: string[] }

function Choices({ label, list, picked, toggle }: { label: string; list: TripExpense[]; picked: Set<string>; toggle: (ids: string[], on: boolean) => void }) {
  return (
    <ul className="divide-y divide-border-soft rounded-xl border border-border-soft" aria-label={label}>
      {list.map((e) => (
        <li key={e.id}><label className={`flex min-h-11 flex-wrap items-center gap-x-3 px-3 py-2 text-sm ${picked.has(e.id) ? 'bg-primary-soft' : ''}`}>
          <input type="checkbox" checked={picked.has(e.id)} onChange={(ev) => toggle([e.id], ev.target.checked)} className="size-5 accent-primary" />
          <span className="tnum text-muted-foreground">{e.date}</span><b>{e.description}</b><span className="text-muted-foreground">{e.category ?? 'No category'}{e.sub_category ? ` > ${e.sub_category}` : ''}{e.friend ? ', paid by a friend' : ''}</span><span className="tnum ml-auto font-semibold">{formatMoney(e.amount)}</span>
        </label></li>
      ))}
    </ul>
  )
}

function TripForm({ trip, expenses, busy, save, cancel }: { trip: Trip | null; expenses: TripExpense[]; busy: boolean; save: (b: Body) => void; cancel: () => void }) {
  const [name, setName] = useState(trip?.name ?? '')
  const [start, setStart] = useState(trip?.start ?? '')
  const [end, setEnd] = useState(trip?.end ?? '')
  const [picked, setPicked] = useState<Set<string>>(new Set(expenses.filter((e) => trip && e.trip_id === trip.id).map((e) => e.id)))
  const dates = Boolean(start && end && end >= start)
  const free = expenses.filter((e) => e.trip_id === null || e.trip_id === trip?.id)
  const near = dates ? free.filter((e) => during(e, start, end)) : []
  const early = dates ? free.filter((e) => bookedEarlier(e, start)) : []
  const listed = free.filter((e) => near.includes(e) || (picked.has(e.id) && !early.includes(e))) // newest first, as the API sends them
  const chosen = free.filter((e) => picked.has(e.id)), taken = dates ? expenses.filter((e) => !free.includes(e) && during(e, start, end)).length : 0
  const all = near.length > 0 && near.every((e) => picked.has(e.id))
  const toggle = (ids: string[], on: boolean) => { const n = new Set(picked); for (const i of ids) { if (on) n.add(i); else n.delete(i) } setPicked(n) }
  return (
    <form className="space-y-5" aria-label="Trip" onSubmit={(e: FormEvent) => { e.preventDefault(); if (dates) save({ name, start, end, expenses: chosen.map((x) => x.id) }) }}>
      <div className="grid gap-4 md:grid-cols-3">
        <label className="block text-sm"><span className="font-semibold">Trip name</span><input required maxLength={100} value={name} onChange={(e) => setName(e.target.value)} className={input} /></label>
        <DateField label="First day" value={start} onChange={(v) => { setStart(v); if (v && (!end || end < v)) setEnd(v) }} />
        <DateField label="Last day" value={end} min={start} onChange={setEnd} />
      </div>
      {!dates ? <p className="text-sm text-muted-foreground">{start && end ? 'The last day must be on or after the first day.' : 'Enter the dates to see what you spent then.'}</p> : (
        <fieldset className="space-y-3">
          <legend className="text-sm font-semibold">Tick what belongs to this trip</legend>
          <p className="max-w-prose text-xs text-muted-foreground">These were charged on those dates or up to {LATE_DAYS} days after, because cards post late. Leave out bills and anything bought at home.{taken ? ` ${taken} more ${taken === 1 ? 'is' : 'are'} already in another trip.` : ''}</p>
          {near.length ? <label className="flex min-h-11 items-center gap-3 text-sm font-semibold"><input type="checkbox" checked={all} onChange={(e) => toggle(near.map((x) => x.id), e.target.checked)} className="size-5 accent-primary" />Tick all {near.length} on these dates</label> : null}
          {listed.length ? (
            <Choices label="Expenses to choose from" list={listed} picked={picked} toggle={toggle} />
          ) : <p className="text-sm text-muted-foreground">Nothing was charged on these dates.</p>}
          {early.length ? <><p className="text-sm font-semibold">Travel you paid for before the trip</p><Choices label="Travel paid for earlier" list={early} picked={picked} toggle={toggle} /></> : null}
          <Finder label="Add anything else" hint="Name, category, date or amount" rows={free.filter((e) => !listed.includes(e) && !early.includes(e))} note={(e) => `${e.category ?? ''}${e.sub_category ? ` > ${e.sub_category}` : ''}`} empty="No other expenses." onPick={(e) => toggle([e.id], true)} />
          <p role="status" className="text-sm">{chosen.length} chosen, <b>{formatMoney(totals(chosen, start, end, () => '').total)}</b> in total.</p>
        </fieldset>
      )}
      <div className="flex gap-3"><button type="submit" disabled={busy || !dates} className={primary}>Save trip</button><button type="button" className={button} onClick={cancel}>Cancel</button></div>
    </form>
  )
}

function Summary({ trip, list, kind, busy, setKind }: { trip: Trip; list: TripExpense[]; kind: (e: TripExpense) => Kind; busy: boolean; setKind: (e: TripExpense, k: Kind) => void }) {
  const t = totals(list, trip.start, trip.end, kind), other = list.filter((e) => kind(e) === 'Other').length
  return (
    <section aria-labelledby="tv-h" className={`space-y-5 ${card}`}>
      <h2 id="tv-h" className="text-xl font-semibold">{trip.name}</h2>
      <div className="grid gap-4 md:grid-cols-3">
        <Kpi icon={Wallet} label="Trip Total" value={formatMoney(t.total)} caption={`${trip.start} to ${trip.end}`} />
        <Kpi icon={CalendarDays} label="Cost per Day" value={formatMoney(t.perDay)} caption={`${t.days} day${t.days === 1 ? '' : 's'}`} />
        <Kpi icon={Receipt} label="Expenses" value={String(list.length)} caption="At your share" />
      </div>
      {list.length ? <>
        <RankBars rows={t.groups} />
        <p className="max-w-prose text-sm text-muted-foreground">{other ? <b className="text-foreground">{other} still under Other. </b> : null}Types are worked out from the vendor. Change one below and the same vendor follows, on every trip. Your normal categories stay as they are.</p>
        <div className="overflow-x-auto">
          <Sortable rows={list} th="py-2 pr-3 font-semibold" cols={[['Date', (e) => e.date], ['Description', (e) => e.description], ['Type', kind], ['Category', (e) => e.category], ['Amount', (e) => e.amount, 'text-right']]}>{(rows, head) => (
            <table className="w-full text-sm">
              <caption className="sr-only">Expenses of {trip.name}</caption>
              <thead><tr className="border-b border-border text-left">{head}</tr></thead>
              <tbody>{rows.map((e) => (
                <tr key={e.id} className="border-b border-border-soft"><td className="tnum py-2 pr-3 whitespace-nowrap">{e.date}</td><td className="py-2 pr-3">{e.description}{e.friend ? <span className="text-muted-foreground"> (paid by a friend)</span> : null}</td>
                  <td className="py-1 pr-3"><select aria-label={`Type of ${e.description}, ${e.date}`} disabled={busy} value={kind(e)} onChange={(ev) => setKind(e, ev.target.value as Kind)} className="min-h-11 rounded-lg border border-input bg-card px-2">{KINDS.map((k) => <option key={k}>{k}</option>)}</select></td>
                  <td className="py-2 pr-3 text-muted-foreground">{e.category ?? '—'}{e.sub_category ? ` > ${e.sub_category}` : ''}</td><td className="tnum py-2 pr-3 text-right">{formatMoney(e.amount)}</td></tr>
              ))}</tbody>
            </table>
          )}</Sortable>
        </div>
      </> : <p className="text-sm text-muted-foreground">No expenses in this trip yet. Use Edit to add some.</p>}
    </section>
  )
}

export function TripsView({ data, source, onChanged = () => {} }: { data: TripData; source: Source; onChanged?: () => void }) {
  const [form, setForm] = useState<string | null>(null) // 'new' or the id of the trip being edited
  const [open, setOpen] = useState<string | null>(null) // null = the latest trip
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const of = (id: string) => data.expenses.filter((e) => e.trip_id === id)
  const kind = kindOf(data.expenses)
  const rows = data.trips.map((t) => ({ ...t, ...totals(of(t.id), t.start, t.end, kind) }))
  const editing = data.trips.find((t) => t.id === form) ?? null, shown = data.trips.find((t) => t.id === open) ?? data.trips[0]

  async function send(method: 'POST' | 'PUT' | 'DELETE', path: string, body: unknown, ok: string) {
    setBusy(true)
    const r = await api<{ id?: string }>(method, path, body)
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setMsg({ ok, error: null }); setForm(null); setOpen(r.data.id ?? null); onChanged()
  }
  async function setKind(e: TripExpense, k: Kind) {
    setBusy(true)
    const r = await api('PUT', `/api/trips/${e.trip_id}/kind`, { expense: e.id, kind: k })
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setMsg({ ok: `${e.description} now counts as ${k}.`, error: null }); onChanged()
  }
  const edit = (id: string) => { setMsg({ ok: null, error: null }); setForm(id); window.scrollTo({ top: 0 }) }
  const link = 'inline-flex min-h-11 items-center gap-1.5 rounded-lg px-3 font-semibold'
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Trips</h1>
        <p className="mt-1 text-muted-foreground">What each trip cost. Your monthly reports do not change.</p>
        <SourceNote source={source} />
      </header>
      {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : msg.ok ? <p role="status" className="text-sm font-semibold">{msg.ok}</p> : null}
      {form ? (
        <section aria-labelledby="tf-h" className={`space-y-5 ${card}`}>
          <h2 id="tf-h" className="text-xl font-semibold">{editing ? 'Edit trip' : 'Add a trip'}</h2>
          <TripForm key={form} trip={editing} expenses={data.expenses} busy={busy} cancel={() => setForm(null)}
            save={(b) => void send(editing ? 'PUT' : 'POST', editing ? `/api/trips/${editing.id}` : '/api/trips', b, `Saved ${b.name.trim()}.`)} />
        </section>
      ) : <button type="button" className={`inline-flex items-center gap-2 ${primary}`} onClick={() => edit('new')}><Plus aria-hidden="true" className="size-4" />Add a trip</button>}
      {rows.length ? (
        <section aria-labelledby="tl-h" className={`space-y-3 ${card}`}>
          <h2 id="tl-h" className="text-xl font-semibold">Your trips</h2>
          <div className="overflow-x-auto">
            <Sortable rows={rows} th="py-2 pr-3 font-semibold" cols={[['Trip', (t) => t.name], ['Dates', (t) => t.start], ['Days', (t) => t.days, 'text-right'], ['Per day', (t) => t.perDay, 'text-right'], ['Total', (t) => t.total, 'text-right']]}>{(sorted, head) => (
              <table className="w-full text-sm">
                <caption className="sr-only">Trips and their cost</caption>
                <thead><tr className="border-b border-border text-left">{head}<th className="py-2"><span className="sr-only">Actions</span></th></tr></thead>
                <tbody>{sorted.map((t) => (
                  <tr key={t.id} className={`border-b border-border-soft ${t.id === shown?.id ? 'bg-primary-soft' : ''}`}>
                    <td className="py-1 pr-3"><button type="button" aria-pressed={t.id === shown?.id} onClick={() => setOpen(t.id)} className="min-h-11 text-left font-semibold text-primary underline">{t.name}</button></td>
                    <td className="tnum py-1 pr-3 whitespace-nowrap">{t.start} to {t.end}</td><td className="tnum py-1 pr-3 text-right">{t.days}</td><td className="tnum py-1 pr-3 text-right">{formatMoney(t.perDay)}</td><td className="tnum py-1 pr-3 text-right font-semibold">{formatMoney(t.total)}</td>
                    <td className="py-1 text-right whitespace-nowrap">
                      <button type="button" aria-label={`Edit ${t.name}`} onClick={() => edit(t.id)} className={`${link} text-primary hover:bg-primary-soft`}><Pencil aria-hidden="true" className="size-4" />Edit</button>
                      <button type="button" disabled={busy} aria-label={`Delete ${t.name}`} onClick={() => { if (window.confirm(`Delete the trip ${t.name}? Its expenses stay in your transactions.`)) void send('DELETE', `/api/trips/${t.id}`, undefined, `Deleted ${t.name}. Its expenses are still in your transactions.`) }} className={`${link} text-alert hover:bg-alert/10`}><Trash2 aria-hidden="true" className="size-4" />Delete</button>
                    </td>
                  </tr>
                ))}</tbody>
              </table>
            )}</Sortable>
          </div>
        </section>
      ) : null}
      {shown && !form ? <Summary key={shown.id} trip={shown} list={of(shown.id)} kind={kind} busy={busy} setKind={(e, k) => void setKind(e, k)} /> : null}
    </div>
  )
}

export default function TripsPage() {
  const [version, setVersion] = useState(0) // a new query string refetches while the page stays put
  return <Live path={`/api/trips?v=${version}`} demo={demo}>{(d, s) => <TripsView data={d} source={s} onChanged={() => setVersion((v) => v + 1)} />}</Live>
}
