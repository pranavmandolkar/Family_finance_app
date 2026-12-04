import { useState, type ReactNode } from 'react'
import { DateField, Select } from '@/components/fields'
import { formatMoney } from '@/lib/money'
import { send, type Item, type Route } from './client'
import { blank, FREQUENCIES, fromItem, NOUN, toBody, type Form } from './form'

function Text({ label, value, onChange, list, options, required }: { label: string; value: string; onChange: (v: string) => void; list?: string; options?: string[]; required?: boolean }) {
  return (
    <label className="block text-sm">
      <span className="font-semibold">{label}</span>
      <input type="text" value={value} required={required} list={list} onChange={(e) => onChange(e.target.value)} className="mt-1 block min-h-11 w-full rounded-sm border border-input bg-card px-3" />
      {list ? <datalist id={list}>{options?.map((o) => <option key={o} value={o} />)}</datalist> : null}
    </label>
  )
}

const day = (d: string | null) => d ?? '—'

export function ItemSection({ route, rows, categories, subcategories, onChanged }: {
  route: Route; rows: Item[]; categories: string[]; subcategories: string[]; onChanged: () => Promise<void>
}) {
  const [form, setForm] = useState(() => blank())
  const [editing, setEditing] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const set = <K extends keyof Form>(k: K, v: Form[K]) => setForm((f) => ({ ...f, [k]: v }))
  const noun = NOUN[route]
  const label = (it: Item) => (route === 'income' ? `${it.person} - ${it.income_source}` : (it.description ?? ''))

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true); setError(null)
    const body = toBody(form)
    const err = await send(editing ? 'PUT' : 'POST', `/api/inputs/${route}${editing ? `/${editing}` : ''}`, body)
    setBusy(false)
    if (err) return setError(err)
    setForm(blank()); setEditing(null)
    await onChanged()
  }

  async function remove(it: Item) {
    if (!window.confirm(`Delete ${label(it)}?`)) return
    const err = await send('DELETE', `/api/inputs/${route}/${it.id}`)
    if (err) return setError(err)
    if (editing === it.id) { setForm(blank()); setEditing(null) }
    await onChanged()
  }

  const head = (cols: string[]) => <tr className="border-b border-border text-left">{cols.map((c, i) => <th key={c} className={`py-2 font-semibold ${c === 'Amount' ? 'text-right' : ''} ${i === cols.length - 1 ? 'w-40' : ''}`}>{c}</th>)}</tr>
  const cols = route === 'income' ? ['Person', 'Source', 'Amount', 'Frequency', 'Start', 'End', 'Actions']
    : route === 'adjustments' ? ['Description', 'Amount', 'Frequency', 'Category', 'Sub-category', 'Start', 'End', 'Actions']
    : ['Description', 'Amount', 'Frequency', 'Category', 'Sub-category', 'Type', 'Start', 'End', 'Actions']
  const cells = (it: Item): ReactNode[] => {
    const money = <span className="tnum">{formatMoney(it.amount)}</span>
    return route === 'income' ? [it.person, it.income_source, money, it.frequency, day(it.start_month), day(it.end_month)]
      : route === 'adjustments' ? [it.description, money, it.frequency, it.category ?? '—', it.sub_category ?? '—', day(it.start_month), day(it.end_month)]
      : [it.description, money, it.frequency, it.category ?? '—', it.sub_category ?? '—', it.payment_type ?? '—', day(it.start_month), day(it.end_month)]
  }

  return (
    <section aria-labelledby={`${route}-h`} className="space-y-4">
      <h2 id={`${route}-h`} className="text-xl font-semibold">{{ income: 'Income Sources', payments: 'Recurring Payments', budget: 'Monthly Budget', adjustments: 'One Time Adjustments' }[route]}</h2>
      {rows.length ? (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="sr-only">Current {noun.toLowerCase()}s</caption>
            <thead>{head(cols)}</thead>
            <tbody>{rows.map((it) => (
              <tr key={it.id} className="border-b border-border-soft">
                {cells(it).map((c, i) => <td key={i} className={`py-2 ${i === 2 && route === 'income' || i === 1 && route !== 'income' ? 'text-right' : ''}`}>{c}</td>)}
                <td className="py-1">
                  <button type="button" className="min-h-11 px-3 text-primary underline" aria-label={`Edit ${label(it)}`} onClick={() => { setForm(fromItem(it)); setEditing(it.id); setError(null) }}>Edit</button>
                  <button type="button" className="min-h-11 px-3 text-alert underline" aria-label={`Delete ${label(it)}`} onClick={() => remove(it)}>Delete</button>
                </td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      ) : <p className="text-sm text-muted-foreground">None yet.</p>}

      <details className="rounded-sm border border-border p-4" open={editing !== null || undefined}>
        <summary className="min-h-11 cursor-pointer text-sm font-semibold">{editing ? `Edit ${noun}` : `Add ${noun}`}</summary>
        <form onSubmit={submit} className="mt-3 grid max-w-xl gap-4 sm:grid-cols-2">
          {route === 'income' ? <>
            <Text label="Person" value={form.person} onChange={(v) => set('person', v)} required />
            <Text label="Source (defaults to the person)" value={form.income_source} onChange={(v) => set('income_source', v)} />
          </> : <div className="sm:col-span-2"><Text label="Description" value={form.description} onChange={(v) => set('description', v)} required /></div>}
          <label className="block text-sm">
            <span className="font-semibold">Amount</span>
            <input type="number" inputMode="decimal" min="0.01" step="0.01" required value={form.amount} onChange={(e) => set('amount', e.target.value)} className="mt-1 block min-h-11 w-full rounded-sm border border-input bg-card px-3" />
          </label>
          <Select label="Frequency" value={form.frequency} options={FREQUENCIES[route].map((f) => ({ value: f, label: f }))} onChange={(v) => set('frequency', v)} />
          {route !== 'income' ? <>
            <Text label="Category" value={form.category} onChange={(v) => set('category', v)} list={`${route}-cats`} options={route === 'adjustments' ? [] : categories} required={route !== 'adjustments'} />
            <Text label="Sub-category (defaults to General)" value={form.sub_category} onChange={(v) => set('sub_category', v)} list={`${route}-subs`} options={subcategories} />
          </> : null}
          {route === 'payments' || route === 'budget'
            ? <Select label="Payment Type" value={form.payment_type} options={[{ value: 'Fixed', label: 'Fixed' }, { value: 'Variable', label: 'Variable' }]} onChange={(v) => set('payment_type', v)} /> : null}
          <DateField label="Start Month" value={form.start_month} onChange={(v) => set('start_month', v)} />
          <div>
            <label className="flex min-h-11 items-center gap-3 text-sm font-semibold">
              <input type="checkbox" checked={form.hasEnd} onChange={(e) => set('hasEnd', e.target.checked)} className="size-5 accent-primary" />
              This item has an end date
            </label>
            {form.hasEnd ? <DateField label="End Month" value={form.end_month} onChange={(v) => set('end_month', v)} /> : null}
          </div>
          <div className="flex gap-3 sm:col-span-2">
            <button type="submit" disabled={busy} className="min-h-11 rounded-sm bg-primary px-5 text-sm font-semibold text-primary-foreground disabled:opacity-60">Save {noun}</button>
            <button type="button" className="min-h-11 rounded-sm border border-input px-5 text-sm font-semibold" onClick={() => { setForm(blank()); setEditing(null); setError(null) }}>{editing ? 'Cancel' : 'Clear Form'}</button>
          </div>
          {error ? <p role="alert" className="text-sm font-semibold text-alert sm:col-span-2">{error}</p> : null}
        </form>
      </details>
    </section>
  )
}
