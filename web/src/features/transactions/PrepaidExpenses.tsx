import { useState, type FormEvent } from 'react'
import { Pencil, Trash2 } from 'lucide-react'
import { DateField } from '@/components/fields'
import { Sortable } from '@/components/Sortable'
import { formatMoney } from '@/lib/money'
import type { TxRow } from './compute'
import { endAfter, partDays, summary, unusedPart, type Plan } from './prepaid'
import { api } from './rules'
import { button, input, primary } from './shared'
import { Finder } from './SharedExpenses'

const TODAY = new Date().toISOString().slice(0, 10) // UTC, like the API's "today"
type Charge = { id: string; date: string; description: string; amount: number; category: string | null; plan: Plan | null } // amount = the household's part

function PlanForm({ charge, busy, save, cancel }: { charge: Charge; busy: boolean; save: (p: Plan) => void; cancel: () => void }) {
  const p = charge.plan
  const [start, setStart] = useState(p?.start ?? charge.date)
  const [end, setEnd] = useState(p?.end ?? endAfter(charge.date, 6))
  const [months, setMonths] = useState(String(p ? partDays(p.start, p.end).length : 6))
  const [stopped, setStopped] = useState(p?.cancelled != null)
  const [last, setLast] = useState(p?.cancelled ?? '')
  const [refund, setRefund] = useState<string | null>(p?.cancelled ? String(p.refund) : null) // null = follow the unused months
  const n = Number(months), whole = (v: number) => Number.isInteger(v) && v >= 1 && v <= 120
  const dates = Boolean(start && end && end >= start), covered = dates && (!stopped || (last >= start && last <= end))
  const back = !stopped ? '0' : refund ?? (covered ? unusedPart(charge.amount, start, end, last).toFixed(2) : '')
  const plan: Plan = { start, end, cancelled: stopped ? last : null, refund: Number(back) }
  const s = covered ? summary(charge.amount, plan, TODAY) : null
  return (
    <form className="space-y-5" aria-label="Prepaid plan" onSubmit={(e: FormEvent) => { e.preventDefault(); if (covered) save(plan) }}>
      <p className="rounded-xl bg-primary-soft p-3 text-sm"><b>{charge.description}</b>, <span className="tnum">{formatMoney(charge.amount)}</span><span className="block text-muted-foreground">Paid <span className="tnum">{charge.date}</span>, {charge.category ?? 'No category'}</span></p>
      <div className="grid gap-4 md:grid-cols-3">
        <DateField label="Coverage starts" value={start} onChange={(v) => { setStart(v); if (v && whole(n)) setEnd(endAfter(v, n)) }} />
        <label className="block text-sm"><span className="font-semibold">Months</span>
          <input required type="number" inputMode="numeric" min="1" max="120" step="1" value={months} onChange={(e) => { setMonths(e.target.value); const v = Number(e.target.value); if (start && whole(v)) setEnd(endAfter(start, v)) }} className={input} /></label>
        <DateField label="Coverage ends" value={end} min={start} onChange={(v) => { setEnd(v); if (v && start && v >= start) setMonths(String(partDays(start, v).length)) }} />
      </div>
      <label className="flex min-h-11 items-center gap-3 text-sm font-semibold"><input type="checkbox" checked={stopped} onChange={(e) => { setStopped(e.target.checked); if (!last) setLast(TODAY < start ? start : TODAY > end ? end : TODAY) }} className="size-5 accent-primary" />Cancelled early</label>
      {stopped ? (
        <div className="grid gap-4 md:grid-cols-3">
          <DateField label="Last day covered" value={last} min={start} max={end} onChange={setLast} />
          <label className="block text-sm"><span className="font-semibold">Refund (your part)</span>
            <input required type="number" inputMode="decimal" min="0" max={charge.amount} step="0.01" value={back} onChange={(e) => setRefund(e.target.value)} className={input} aria-describedby="refund-hint" />
            <span id="refund-hint" className="text-xs text-muted-foreground">{refund === null ? 'Estimated from the unused months. Change it to what you really got back.' : 'What you really got back.'}</span></label>
        </div>
      ) : null}
      {s ? <p role="status" className="text-sm">Reports count {formatMoney(s.net)} as <b>{formatMoney(s.monthly)} a month</b> for {s.months} month{s.months === 1 ? '' : 's'}, from <span className="tnum">{s.from}</span> to <span className="tnum">{s.to}</span>. Each part counts once its day arrives.</p>
        : <p role="alert" className="text-sm font-semibold text-alert">{dates ? 'The last day covered must be between the start and end dates.' : 'Coverage must end on or after the day it starts.'}</p>}
      <div className="flex gap-3"><button type="submit" disabled={busy || !covered} className={primary}>Save</button><button type="button" className={button} onClick={cancel}>Cancel</button></div>
    </form>
  )
}

/** Charges paid up front for several months, counted month by month. */
export function PrepaidExpenses({ rows, onChanged }: { rows: TxRow[]; onChanged: () => void }) {
  const [picked, setPicked] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const charges = rows.flatMap((r): Charge[] => (r.id && r.Amount > 0 && r.Share !== 0
    ? [{ id: r.id, date: r.Date.slice(0, 10), description: r.Description, amount: Math.min(r.Share ?? r.Amount, r.Amount), category: r.Enhanced_Category, plan: r.Prepaid ?? null }] : [])).reverse() // newest first
  const charge = charges.find((c) => c.id === picked)
  const plans = charges.flatMap((c) => (c.plan ? [{ ...c, plan: c.plan, ...summary(c.amount, c.plan, TODAY) }] : []))

  async function send(method: 'PUT' | 'DELETE', path: string, body: unknown, ok: string) {
    setBusy(true)
    const r = await api(method, path, body)
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setMsg({ ok, error: null }); setPicked(null); onChanged()
  }
  return (
    <div className="space-y-6">
      <section aria-labelledby="pp-h" className="space-y-5 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="pp-h" className="text-xl font-semibold">{charge?.plan ? 'Edit prepaid expense' : 'Add a prepaid expense'}</h2>
        {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : msg.ok ? <p role="status" className="text-sm font-semibold">{msg.ok}</p> : null}
        {charge ? <PlanForm key={charge.id} charge={charge} busy={busy} cancel={() => setPicked(null)} save={(p) => void send('PUT', '/api/prepaid', { id: charge.id, ...p }, `Saved. Reports now spread ${charge.description}.`)} />
          : <Finder label="Find the payment" hint="Insurance, date or amount" rows={charges.filter((c) => !c.plan)} note={(c) => c.category} empty="No transactions to spread." onPick={(c) => { setMsg({ ok: null, error: null }); setPicked(c.id) }} />}
      </section>
      <section aria-labelledby="pl-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="pl-h" className="text-xl font-semibold">Your prepaid expenses</h2>
        {plans.length ? (
          <div className="overflow-x-auto">
            <Sortable rows={plans} th="py-2 pr-3 font-semibold" cols={[['Paid', (x) => x.date], ['Description', (x) => x.description], ['Category', (x) => x.category], ['Cost', (x) => x.net, 'text-right'], ['Per month', (x) => x.monthly, 'text-right'], ['Counted so far', (x) => x.counted, 'text-right'], ['Status', (x) => x.status]]}>{(sorted, head) => (
              <table className="w-full text-sm">
                <caption className="sr-only">Prepaid expenses and how much of each has been counted</caption>
                <thead><tr className="border-b border-border text-left">{head}<th className="py-2"><span className="sr-only">Actions</span></th></tr></thead>
                <tbody>{sorted.map((x) => (
                  <tr key={x.id} className="border-b border-border-soft">
                    <td className="tnum py-1 pr-3 whitespace-nowrap">{x.date}</td><td className="py-1 pr-3">{x.description}</td><td className="py-1 pr-3">{x.category ?? '—'}</td>
                    <td className="tnum py-1 pr-3 text-right">{formatMoney(x.net)}{x.plan.refund ? <span className="block text-xs text-muted-foreground">after {formatMoney(x.plan.refund)} back</span> : null}</td>
                    <td className="tnum py-1 pr-3 text-right">{formatMoney(x.monthly)}</td><td className="tnum py-1 pr-3 text-right">{formatMoney(x.counted)}</td><td className="py-1 pr-3">{x.status}</td>
                    <td className="py-1 text-right whitespace-nowrap">
                      <button type="button" aria-label={`Edit or cancel ${x.description}, ${x.date}`} onClick={() => { setMsg({ ok: null, error: null }); setPicked(x.id); document.getElementById('pp-h')?.scrollIntoView({ block: 'center' }) }} className="inline-flex min-h-11 items-center gap-1.5 rounded-lg px-3 font-semibold text-primary hover:bg-primary-soft"><Pencil aria-hidden="true" className="size-4" />Edit or cancel</button>
                      <button type="button" disabled={busy} aria-label={`Remove ${x.description}, ${x.date}`} onClick={() => { if (window.confirm(`Stop spreading ${x.description}? Reports will count the full ${formatMoney(x.amount)} on ${x.date} again.`)) void send('DELETE', `/api/prepaid/${encodeURIComponent(x.id)}`, undefined, `${x.description} counts in full again.`) }} className="inline-flex min-h-11 items-center gap-1.5 rounded-lg px-3 font-semibold text-alert hover:bg-alert/10"><Trash2 aria-hidden="true" className="size-4" />Remove</button>
                    </td>
                  </tr>
                ))}</tbody>
              </table>
            )}</Sortable>
          </div>
        ) : <p className="text-sm text-muted-foreground">Nothing is spread yet.</p>}
      </section>
    </div>
  )
}
