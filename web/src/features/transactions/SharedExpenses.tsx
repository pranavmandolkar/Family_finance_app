import { useCallback, useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { Pencil, Plus, Trash2, X } from 'lucide-react'
import { DateField, Segmented } from '@/components/fields'
import { Sortable } from '@/components/Sortable'
import { formatMoney } from '@/lib/money'
import type { TxRow } from './compute'
import { api } from './rules'
import { allocate, button, input, matches, mergeLines, open, paid, primary, shares, type Bill, type Friend, type Payment, type Repay, type SharedData } from './shared'

const SHOWN = 8
export type Line = Omit<Repay, 'amount'> & { amount: string }
const lines = (r: Repay[]): Line[] => r.map((x) => ({ ...x, amount: String(x.amount) }))
const toBody = (l: Line[]) => l.map((x) => ({ ...x, amount: Number(x.amount) }))
type Save = (method: 'POST' | 'PUT' | 'DELETE', path: string, body: unknown, ok: string) => Promise<boolean>

/** A search box over rows; picking one hands it back. */
export function Finder<T extends { id: string; date: string; description: string; amount: number }>({ label, hint, rows, note, onPick, empty }: {
  label: string; hint: string; rows: T[]; note: (r: T) => ReactNode; onPick: (r: T) => void; empty: string
}) {
  const [q, setQ] = useState('')
  const hits = rows.filter((r) => matches(q.trim(), r))
  return (
    <div className="space-y-2">
      <label className="block max-w-xl text-sm"><span className="font-semibold">{label}</span><input type="search" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') e.preventDefault() }} placeholder={hint} className={input} /></label>
      {!rows.length ? <p className="text-sm text-muted-foreground">{empty}</p> : !hits.length ? <p role="status" className="text-sm text-muted-foreground">Nothing matches.</p> : (
        <ul className="divide-y divide-border-soft rounded-xl border border-border-soft">
          {hits.slice(0, SHOWN).map((r) => (
            <li key={r.id}><button type="button" onClick={() => onPick(r)} className="flex min-h-11 w-full flex-wrap items-center justify-between gap-x-4 px-3 py-2 text-left text-sm hover:bg-primary-soft">
              <span><span className="tnum mr-3 text-muted-foreground">{r.date}</span><b>{r.description}</b> <span className="text-muted-foreground">{note(r)}</span></span><span className="tnum font-semibold">{formatMoney(r.amount)}</span>
            </button></li>
          ))}
        </ul>
      )}
      {hits.length > SHOWN ? <p className="text-xs text-muted-foreground">{hits.length - SHOWN} more. Type to narrow it down.</p> : null}
    </div>
  )
}

/** The payments tallied against one bill: found Zelle/Venmo lines and manual entries, each with the part that belongs to this bill. */
export function Payments({ incoming, amountLabel = 'For this bill', payments, value, onChange, refresh, onPick }: {
  incoming: boolean; amountLabel?: string; payments: Payment[]; value: Line[]; onChange: (l: Line[]) => void; refresh: ReactNode; onPick?: (p: Payment) => void
}) {
  const [all, setAll] = useState(false)
  const used = new Set(value.map((v) => v.payment_id))
  const unused = payments.filter((p) => p.incoming === incoming && p.left > 0 && !used.has(p.id)), own = unused.filter((p) => p.household).length
  const edit = (i: number, patch: Partial<Line>) => onChange(value.map((v, j) => (j === i ? { ...v, ...patch } : v)))
  return (
    <fieldset className="space-y-3">
      <legend className="mb-2 text-base font-semibold">{incoming ? 'What friends paid you back' : 'What you paid the friend back'}</legend>
      {value.map((v, i) => (
        <div key={v.payment_id ?? `m${i}`} className="grid items-end gap-3 rounded-xl border border-border-soft p-3 md:grid-cols-[1fr_2fr_1fr_auto]">
          {v.payment_id ? <p className="text-sm md:col-span-2"><span className="tnum mr-3 text-muted-foreground">{v.date}</span><b>{v.description}</b></p> : <>
            <DateField label="Date" value={v.date} onChange={(date) => edit(i, { date })} />
            <label className="block text-sm"><span className="font-semibold">Who / how</span><input required maxLength={200} value={v.description} onChange={(e) => edit(i, { description: e.target.value })} placeholder="Sam, cash" className={input} /></label>
          </>}
          <label className="block text-sm"><span className="font-semibold">{amountLabel}</span><input required type="number" inputMode="decimal" min="0.01" step="0.01" value={v.amount} onChange={(e) => edit(i, { amount: e.target.value })} className={input} /></label>
          <button type="button" className={button} aria-label={`Remove ${v.description || 'this payment'}`} onClick={() => onChange(value.filter((_, j) => j !== i))}><X aria-hidden="true" className="size-4" />Remove</button>
        </div>
      ))}
      <Finder label={`Find ${incoming ? 'an incoming' : 'an outgoing'} Zelle or Venmo payment`} hint="Name, date or amount" rows={all ? unused : unused.filter((p) => !p.household)}
        note={(p) => `${p.account}${p.left < p.amount ? `, ${formatMoney(p.left)} not used yet` : ''}`} empty={`No unused ${incoming ? 'incoming' : 'outgoing'} payments.`}
        onPick={(p) => { onChange([...value, { payment_id: p.id, date: p.date, description: p.description, amount: String(p.left) }]); onPick?.(p) }} />
      {own ? <p className="text-xs text-muted-foreground">{all ? `Showing ${own}` : `${own} hidden`}: to or from a name in your Inputs & Budget income sources, so probably your own household. <button type="button" className="min-h-6 font-semibold underline" onClick={() => setAll(!all)}>{all ? 'Hide' : 'Show'}</button></p> : null}
      <div className="flex flex-wrap gap-3">
        <button type="button" className={button} onClick={() => onChange([...value, { payment_id: null, date: '', description: '', amount: '' }])}><Plus aria-hidden="true" className="size-4" />Add a payment by hand</button>
        {refresh}
      </div>
    </fieldset>
  )
}

function Tally({ owed, list, incoming }: { owed: number; list: Line[] | Repay[]; incoming: boolean }) {
  const left = open(owed, list)
  return <span className={`font-semibold ${left > 0 ? 'text-warning' : 'text-positive'}`}>{left > 0 ? `${formatMoney(left)} still ${incoming ? 'owed to you' : 'to pay'}` : left < 0 ? `Settled, ${formatMoney(-left)} extra` : 'Settled'}</span>
}

type Picked = Omit<Bill, 'share' | 'repayments'> & { typed: string | null } // typed null = follow the number of people or the payments
function YouPaid({ rows, data, start, save, done, refresh }: { rows: (TxRow & { id: string; date: string; description: string; amount: number })[]; data: SharedData; start: Bill | null; save: Save; done: () => void; refresh: ReactNode }) {
  const [bills, setBills] = useState<Picked[]>(start ? [{ ...start, typed: String(start.share) }] : [])
  const [list, setList] = useState<Line[]>(lines(start?.repayments ?? []))
  const [people, setPeople] = useState('')
  const saved = (id: string) => data.bills.find((b) => b.id === id) // already shared: carry on from what is saved
  const share = shares(bills, list, Number(people)), many = bills.length > 1
  const total = paid(bills), mine = paid(share.map((amount) => ({ amount }))), ready = share.every((s) => s !== '')
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    const parts = allocate(bills.map((b, i) => ({ id: b.id, date: b.date, owed: Math.max(0, open(b.amount, [{ amount: share[i]! }])) })), toBody(list))
    const body = { bills: bills.map((b, i) => ({ id: b.id, share: Number(share[i]), repayments: parts.get(b.id) })) }
    if (await save('PUT', '/api/shared/bills', body, `Saved. Reports count ${formatMoney(mine)} of ${many ? `these ${bills.length} bills` : bills[0]!.description}.`)) done()
  }
  return (
    <form onSubmit={(e) => void submit(e)} className="space-y-5" aria-label="Bills you paid">
      {bills.length ? (
        <ul className="space-y-3" aria-label="Chosen bills">
          {bills.map((b, i) => (
            <li key={b.id} className="grid items-center gap-3 rounded-xl bg-primary-soft p-3 text-sm md:grid-cols-[2fr_1fr_1fr_auto]">
              <span><b>{b.description}</b><span className="block text-muted-foreground"><span className="tnum">{b.date}</span>, {b.category ?? 'No category'}{b.sub_category ? ` > ${b.sub_category}` : ''}</span></span>
              <span className="tnum font-semibold">{formatMoney(b.amount)}</span>
              <label className="block"><span className="font-semibold">Your share</span><input required type="number" inputMode="decimal" min="0" max={b.amount} step="0.01" value={share[i]} onChange={(e) => setBills(bills.map((x) => (x.id === b.id ? { ...x, typed: e.target.value } : x)))} className={input} aria-label={`Your share of ${b.description}`} aria-describedby="share-hint" /></label>
              <button type="button" className={button} aria-label={`Take out ${b.description}`} onClick={() => { setBills(bills.filter((x) => x.id !== b.id)); setList(mergeLines(list, saved(b.id)?.repayments ?? [], -1)) }}><X aria-hidden="true" className="size-4" />Take out</button>
            </li>
          ))}
        </ul>
      ) : null}
      <Finder label={bills.length ? 'Add another bill' : 'Find the bills you paid'} hint="Restaurant, date or amount" rows={rows.filter((r) => !bills.some((b) => b.id === r.id))} note={(r) => r.Enhanced_Category} empty="No other transactions."
        onPick={(r) => {
          const have = saved(r.id)
          setBills([...bills, { id: r.id, date: r.date, description: r.description, category: r.Enhanced_Category, sub_category: r.Sub_Category, amount: r.amount, typed: have ? String(have.share) : null }])
          if (have) setList(mergeLines(list, have.repayments, 1))
        }} />
      {bills.length ? <>
        <label className="block max-w-xs text-sm"><span className="font-semibold">Split evenly between (people, with you)</span>
          <input type="number" inputMode="numeric" min="1" max="100" step="1" value={people} onChange={(e) => { setPeople(e.target.value); setBills(bills.map((b) => ({ ...b, typed: null }))) }} placeholder="Optional" className={input} aria-describedby="share-hint" /></label>
        <p id="share-hint" className="max-w-prose text-xs text-muted-foreground">Reports count your share. Enter the number of people, or type a share on any bill. Otherwise the payments below are taken off the {many ? 'bills in proportion to their size' : 'bill'}, which is only right once everyone has paid.</p>
        <Payments incoming amountLabel={many ? 'For these bills' : 'For this bill'} payments={data.payments} value={list} onChange={setList} refresh={refresh} />
        {ready ? <p role="status" className="text-sm">{formatMoney(total)} in {many ? `${bills.length} bills` : 'one bill'}, {formatMoney(mine)} yours, {formatMoney(paid(list))} received. <Tally owed={open(total, [{ amount: mine }])} list={list} incoming /></p> : null}
        <div className="flex gap-3"><button type="submit" className={primary}>Save{many ? ` ${bills.length} bills` : ''}</button><button type="button" className={button} onClick={done}>Cancel</button></div>
      </> : null}
    </form>
  )
}

function FriendPaid({ data, start, categories, save, done, refresh }: { data: SharedData; start: Friend | null; categories: string[]; save: Save; done: () => void; refresh: ReactNode }) {
  const [form, setForm] = useState(() => ({ date: start?.date ?? '', description: start?.description ?? '', amount: start ? String(start.amount) : '', category: start?.category ?? '', sub_category: start?.sub_category ?? '', paid_by: start?.paid_by ?? '', total: start?.total == null ? '' : String(start.total) }))
  const [list, setList] = useState<Line[]>(lines(start?.repayments ?? []))
  const set = (k: keyof typeof form) => (v: string) => setForm((f) => ({ ...f, [k]: v }))
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    if (await save(start ? 'PUT' : 'POST', `/api/friend-expenses${start ? `/${start.id}` : ''}`, { ...form, amount: Number(form.amount), total: form.total === '' ? null : Number(form.total), repayments: toBody(list) }, `Saved ${form.description.trim()}.`)) done()
  }
  return (
    <form onSubmit={(e) => void submit(e)} className="space-y-5" aria-label="Something a friend paid for">
      <Payments incoming={false} payments={data.payments} value={list} onChange={setList} refresh={refresh}
        onPick={(p) => setForm((f) => ({ ...f, date: f.date || p.date, amount: f.amount || String(p.left) }))} />
      <div className="space-y-3">
        <h3 className="text-base font-semibold">What it was for</h3>
        <div className="grid gap-3 md:grid-cols-3">
          <DateField label="Date it happened" value={form.date} onChange={set('date')} />
          <label className="block text-sm"><span className="font-semibold">Description</span><input required maxLength={200} value={form.description} onChange={(e) => set('description')(e.target.value)} className={input} /></label>
          <label className="block text-sm"><span className="font-semibold">Who paid</span><input maxLength={100} value={form.paid_by} onChange={(e) => set('paid_by')(e.target.value)} placeholder="Sam" className={input} /></label>
          <label className="block text-sm"><span className="font-semibold">Full bill (optional)</span><input type="number" inputMode="decimal" min={form.amount || '0.01'} step="0.01" value={form.total} onChange={(e) => set('total')(e.target.value)} className={input} /></label>
          <label className="block text-sm"><span className="font-semibold">Your share</span><input required type="number" inputMode="decimal" min="0.01" step="0.01" value={form.amount} onChange={(e) => set('amount')(e.target.value)} className={input} /></label>
          <label className="block text-sm"><span className="font-semibold">Category</span><input required maxLength={100} list="fr-cats" value={form.category} onChange={(e) => set('category')(e.target.value)} className={input} /></label>
          <label className="block text-sm"><span className="font-semibold">Subcategory</span><input maxLength={100} value={form.sub_category} onChange={(e) => set('sub_category')(e.target.value)} placeholder="General" className={input} /></label>
        </div>
        <datalist id="fr-cats">{categories.map((c) => <option key={c} value={c} />)}</datalist>
      </div>
      {Number(form.amount) > 0 ? <p role="status" className="text-sm">{formatMoney(Number(form.amount))} yours, {formatMoney(paid(list))} paid back. <Tally owed={Number(form.amount)} list={list} incoming={false} /></p> : null}
      <div className="flex gap-3"><button type="submit" className={primary}>Save</button><button type="button" className={button} onClick={done}>{start ? 'Cancel' : 'Clear'}</button></div>
    </form>
  )
}

/** Bills shared with friends. The share decides what reports count; the payments are only a tally of who has paid back. */
export function SharedExpenses({ rows, categories, onChanged }: { rows: TxRow[]; categories: string[]; onChanged: () => void }) {
  const [data, setData] = useState<SharedData | null>(null)
  const [who, setWho] = useState<'you' | 'friend'>('you')
  const [edit, setEdit] = useState<{ bill?: Bill; friend?: Friend; key: number }>({ key: 0 }) // a new key starts the form over
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const reload = useCallback(() => { void api<SharedData>('GET', '/api/shared').then((r) => (r.ok ? setData(r.data) : setMsg({ ok: null, error: r.error }))) }, [])
  useEffect(reload, [reload])
  const start = (e: { bill?: Bill; friend?: Friend } = {}) => setEdit((o) => ({ ...e, key: o.key + 1 }))

  const save: Save = async (method, path, body, ok) => {
    setBusy(true)
    const r = await api(method, path, body)
    setBusy(false)
    if (!r.ok) { setMsg({ ok: null, error: r.error }); return false }
    setMsg({ ok, error: null }); reload(); onChanged()
    return true
  }
  async function look() {
    setBusy(true)
    const r = await api<{ added: number }>('POST', '/api/shared/payments/refresh', {})
    setBusy(false)
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setMsg({ ok: r.data.added ? `Found ${r.data.added} new payment${r.data.added === 1 ? '' : 's'}.` : 'No new Zelle or Venmo payments found.', error: null }); reload()
  }
  const refresh = <button type="button" className={button} disabled={busy} onClick={() => void look()}>{busy ? 'Working…' : 'Check my bank for the last 90 days'}</button>
  const spend = rows.flatMap((r) => (r.id && r.Amount > 0 ? [{ ...r, id: r.id, date: r.Date.slice(0, 10), description: r.Description, amount: r.Amount }] : [])).reverse() // newest first
  const all = data ? [
    ...data.bills.filter((b) => b.share > 0 || b.repayments.length).map((b) => ({ ...b, who: 'You', total: b.amount, owed: b.amount - b.share, bill: b as Bill | undefined, friend: undefined as Friend | undefined })),
    ...data.friends.map((f) => ({ ...f, who: f.paid_by ?? 'A friend', share: f.amount, owed: f.amount, bill: undefined, friend: f })),
  ].sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : 0)) : []
  const remove = (x: (typeof all)[number]) => {
    if (!window.confirm(x.friend ? `Delete ${x.description}?` : `Stop sharing ${x.description}? Reports will count the full ${formatMoney(x.total!)} again.`)) return
    void (x.friend ? save('DELETE', `/api/friend-expenses/${x.id}`, undefined, `Deleted ${x.description}.`) : save('PUT', '/api/shares', { ids: [x.id], share: null }, `${x.description} counts in full again.`)).then((ok) => { if (ok) start() })
  }

  return (
    <div className="space-y-6">
      <section aria-labelledby="sh-h" className="space-y-5 rounded-2xl border border-border bg-card p-6 shadow-card">
        <h2 id="sh-h" className="text-xl font-semibold">{edit.bill || edit.friend ? 'Edit shared expense' : 'Add a shared expense'}</h2>
        <Segmented legend="Who paid the bill" value={who} options={[{ value: 'you', label: 'Paid by you' }, { value: 'friend', label: 'Paid by a friend' }]} onChange={(v) => { setWho(v); start() }} />
        {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : msg.ok ? <p role="status" className="text-sm font-semibold">{msg.ok}</p> : null}
        {!data ? (msg.error ? null : <p role="status">Loading…</p>)
          : who === 'you' ? <YouPaid key={edit.key} rows={spend} data={data} start={edit.bill ?? null} save={save} done={() => start()} refresh={refresh} />
          : <FriendPaid key={edit.key} data={data} start={edit.friend ?? null} categories={categories} save={save} done={() => start()} refresh={refresh} />}
      </section>

      {data ? (
        <section aria-labelledby="sl-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
          <h2 id="sl-h" className="text-xl font-semibold">Your shared expenses</h2>
          {all.length ? (
            <div className="overflow-x-auto">
              <Sortable rows={all} th="py-2 pr-3 font-semibold" cols={[['Date', (x) => x.date], ['Description', (x) => x.description], ['Category', (x) => x.category], ['Paid by', (x) => x.who], ['Bill', (x) => x.total, 'text-right'], ['Your share', (x) => x.share, 'text-right'], ['Status', (x) => open(x.owed, x.repayments)]]}>{(sorted, head) => (
                <table className="w-full text-sm">
                  <caption className="sr-only">Shared expenses and what is still open</caption>
                  <thead><tr className="border-b border-border text-left">{head}<th className="py-2"><span className="sr-only">Actions</span></th></tr></thead>
                  <tbody>{sorted.map((x) => (
                    <tr key={`${x.who}${x.id}`} className="border-b border-border-soft">
                      <td className="tnum py-1 pr-3 whitespace-nowrap">{x.date}</td><td className="py-1 pr-3">{x.description}</td><td className="py-1 pr-3">{x.category ?? '—'}</td><td className="py-1 pr-3">{x.who}</td>
                      <td className="tnum py-1 pr-3 text-right">{x.total === null ? '—' : formatMoney(x.total)}</td><td className="tnum py-1 pr-3 text-right">{formatMoney(x.share)}</td>
                      <td className="py-1 pr-3">{x.trip && !x.repayments.length ? <span className="text-muted-foreground">Settle up on the trip {x.trip}</span> : <Tally owed={x.owed} list={x.repayments} incoming={!x.friend} />}</td>
                      <td className="py-1 text-right whitespace-nowrap">
                        <button type="button" aria-label={`Edit ${x.description}, ${x.date}`} onClick={() => { setWho(x.friend ? 'friend' : 'you'); setMsg({ ok: null, error: null }); start({ bill: x.bill, friend: x.friend }); document.getElementById('sh-h')?.scrollIntoView({ block: 'center' }) }} className="inline-flex min-h-11 items-center gap-1.5 rounded-lg px-3 font-semibold text-primary hover:bg-primary-soft"><Pencil aria-hidden="true" className="size-4" />Edit</button>
                        <button type="button" disabled={busy} aria-label={`Remove ${x.description}, ${x.date}`} onClick={() => remove(x)} className="inline-flex min-h-11 items-center gap-1.5 rounded-lg px-3 font-semibold text-alert hover:bg-alert/10"><Trash2 aria-hidden="true" className="size-4" />Remove</button>
                      </td>
                    </tr>
                  ))}</tbody>
                </table>
              )}</Sortable>
            </div>
          ) : <p className="text-sm text-muted-foreground">Nothing shared yet.</p>}
        </section>
      ) : null}
    </div>
  )
}
