import { useState } from 'react'
import { Select } from '@/components/fields'
import { send, type Categories } from './client'

function AddRow({ label, onAdd }: { label: string; onAdd: (name: string) => Promise<string | null> }) {
  const [name, setName] = useState('')
  const [msg, setMsg] = useState<{ error: boolean; text: string } | null>(null)
  async function add(e: React.FormEvent) {
    e.preventDefault()
    const err = await onAdd(name)
    setMsg(err ? { error: true, text: err } : { error: false, text: `Added: ${name.trim()}` })
    if (!err) setName('')
  }
  return (
    <form onSubmit={add} className="flex flex-wrap items-end gap-3">
      <label className="block text-sm">
        <span className="font-semibold">{label}</span>
        <input type="text" required value={name} onChange={(e) => setName(e.target.value)} className="mt-1 block min-h-11 rounded-sm border border-input bg-card px-3" />
      </label>
      <button type="submit" className="min-h-11 rounded-sm border border-input px-4 text-sm font-semibold">Add</button>
      {msg ? <p role={msg.error ? 'alert' : 'status'} className={`w-full text-sm ${msg.error ? 'font-semibold text-alert' : ''}`}>{msg.text}</p> : null}
    </form>
  )
}

export function CategoriesManager({ categories, onChanged }: { categories: Categories; onChanged: () => Promise<void> }) {
  const all = [...new Set([...categories.recurring, ...categories.budget])].sort()
  const [parent, setParent] = useState(all[0] ?? '')
  const add = (body: object) => async (): Promise<string | null> => {
    const err = await send('POST', '/api/categories', body)
    if (!err) await onChanged()
    return err
  }
  const subs = categories.subcategories[parent] ?? []
  return (
    <details className="rounded-2xl border border-border bg-card px-6 py-2 shadow-card">
      <summary className="min-h-11 cursor-pointer text-lg font-semibold">Manage Categories</summary>
      <div className="mt-3 space-y-6">
        <div className="grid gap-6 md:grid-cols-2">
          <div className="space-y-3">
            <h3 className="font-semibold">Recurring Payment Categories</h3>
            <p className="text-sm">{categories.recurring.join(', ')}</p>
            <AddRow label="New recurring category" onAdd={(name) => add({ type: 'recurring', name })()} />
          </div>
          <div className="space-y-3">
            <h3 className="font-semibold">Budget Categories</h3>
            <p className="text-sm">{categories.budget.join(', ')}</p>
            <AddRow label="New budget category" onAdd={(name) => add({ type: 'budget', name })()} />
          </div>
        </div>
        <div className="max-w-md space-y-3">
          <h3 className="font-semibold">Sub-categories</h3>
          <Select label="Category" value={parent} options={all.map((c) => ({ value: c, label: c }))} onChange={setParent} />
          {subs.length ? <p className="text-sm">Current: {subs.join(', ')}</p> : null}
          <AddRow label="New sub-category" onAdd={(name) => add({ type: 'sub', category: parent, name })()} />
        </div>
      </div>
    </details>
  )
}
