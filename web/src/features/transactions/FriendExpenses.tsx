import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { Trash2 } from 'lucide-react'
import { DateField } from '@/components/fields'
import { Sortable } from '@/components/Sortable'
import { formatMoney } from '@/lib/money'
import { api } from './rules'

type Item = { id: string; date: string; description: string; amount: number; category: string; sub_category: string }
const input = 'mt-1 block min-h-11 w-full rounded-lg border border-input bg-card px-3'
const BLANK = { date: '', description: '', amount: '', category: '', sub_category: '' }

/** Shared bills: how to record each case, and the form for the one with no bank transaction (a friend paid). */
export function FriendExpenses({ categories, onChanged }: { categories: string[]; onChanged: () => void }) {
  const [items, setItems] = useState<Item[] | null>(null)
  const [form, setForm] = useState(BLANK)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const reload = useCallback(() => { void api<Item[]>('GET', '/api/friend-expenses').then((r) => (r.ok ? setItems(r.data) : setMsg({ ok: null, error: r.error }))) }, [])
  useEffect(reload, [reload])
  const set = (k: keyof typeof BLANK) => (v: string) => setForm((f) => ({ ...f, [k]: v }))

  async function run(call: ReturnType<typeof api>, ok: string) {
    setBusy(true)
    const r = await call
    setBusy(false)
    if (!r.ok) { setMsg({ ok: null, error: r.error }); return false }
    setMsg({ ok, error: null }); reload(); onChanged()
    return true
  }
  async function add(e: FormEvent) {
    e.preventDefault()
    if (await run(api('POST', '/api/friend-expenses', { ...form, amount: Number(form.amount) }), `Added ${form.description.trim()}.`)) setForm(BLANK)
  }

  return (
    <section aria-labelledby="fr-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
      <h2 id="fr-h" className="text-xl font-semibold">Shared Expenses</h2>
      <ul className="max-w-prose list-disc space-y-1 pl-5 text-sm">
        <li><b>You paid for the group:</b> in Transaction Details, select the transaction and set your share. Reports count only that. When friends pay you back, there is nothing to do.</li>
        <li><b>A friend paid:</b> add your part below, with the date it happened.</li>
        <li><b>You paid a friend back:</b> in Transaction Details, select the payment and choose Mark as settlement, so it isn't counted twice.</li>
      </ul>

      <form onSubmit={(e) => void add(e)} className="space-y-3" aria-labelledby="fr-add">
        <h3 id="fr-add" className="text-lg font-semibold">Add something a friend paid for</h3>
        <div className="grid gap-3 md:grid-cols-3">
          <DateField label="Date" value={form.date} onChange={set('date')} />
          <label className="block text-sm"><span className="font-semibold">Description</span><input required maxLength={200} value={form.description} onChange={(e) => set('description')(e.target.value)} className={input} /></label>
          <label className="block text-sm"><span className="font-semibold">Your share</span><input required type="number" inputMode="decimal" min="0.01" step="0.01" value={form.amount} onChange={(e) => set('amount')(e.target.value)} className={input} /></label>
          <label className="block text-sm"><span className="font-semibold">Category</span><input required maxLength={100} list="fr-cats" value={form.category} onChange={(e) => set('category')(e.target.value)} className={input} /></label>
          <label className="block text-sm"><span className="font-semibold">Subcategory</span><input maxLength={100} value={form.sub_category} onChange={(e) => set('sub_category')(e.target.value)} placeholder="General" className={input} /></label>
        </div>
        <datalist id="fr-cats">{categories.map((c) => <option key={c} value={c} />)}</datalist>
        <button type="submit" disabled={busy} className="min-h-11 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-foreground hover:bg-primary-press disabled:opacity-50">Add expense</button>
      </form>
      {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : <p role="status" className="text-sm">{msg.ok}</p>}

      {items?.length ? (
        <div className="overflow-x-auto">
          <Sortable rows={items} th="py-2 pr-3 font-semibold" cols={[['Date', (x) => x.date], ['Description', (x) => x.description], ['Category', (x) => x.category], ['Subcategory', (x) => x.sub_category], ['Your share', (x) => x.amount, 'text-right']]}>{(sorted, head) => (
            <table className="w-full text-sm">
              <caption className="sr-only">Expenses friends paid for</caption>
              <thead><tr className="border-b border-border text-left">{head}<th className="py-2"><span className="sr-only">Actions</span></th></tr></thead>
              <tbody>{sorted.map((x) => (
                <tr key={x.id} className="border-b border-border-soft">
                  <td className="tnum py-1 pr-3 whitespace-nowrap">{x.date}</td><td className="py-1 pr-3">{x.description}</td><td className="py-1 pr-3">{x.category}</td><td className="py-1 pr-3">{x.sub_category}</td>
                  <td className="tnum py-1 pr-3 text-right">{formatMoney(x.amount)}</td>
                  <td className="py-1 text-right"><button type="button" disabled={busy} aria-label={`Delete ${x.description}, ${x.date}`} onClick={() => { if (window.confirm(`Delete ${x.description}?`)) void run(api('DELETE', `/api/friend-expenses/${x.id}`), `Deleted ${x.description}.`) }}
                    className="inline-flex min-h-11 items-center gap-1.5 rounded-lg px-3 font-semibold text-alert hover:bg-alert/10"><Trash2 aria-hidden="true" className="size-4" />Delete</button></td>
                </tr>
              ))}</tbody>
            </table>
          )}</Sortable>
        </div>
      ) : items ? <p className="text-sm text-muted-foreground">Nothing added yet.</p> : null}
    </section>
  )
}
