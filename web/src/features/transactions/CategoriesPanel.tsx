import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { Trash2 } from 'lucide-react'
import { Segmented } from '@/components/fields'
import { formatMoney } from '@/lib/money'
import { api, previewText, recategorized, tooBroad, type InboxGroup, type Mapping, type Preview, type Rule, type RuleData, type TestResult } from './rules'
import { Sortable } from '@/components/Sortable'

const SECTIONS = [{ value: 'rules', label: 'Vendor Rules' }, { value: 'manual', label: 'Manual Categories' }, { value: 'test', label: 'Test Categorization' }] as const
const input = 'mt-1 block min-h-11 w-full rounded-sm border border-input bg-card px-3'
const button = 'min-h-11 rounded-lg border border-input px-4 text-sm font-semibold hover:bg-primary-soft disabled:opacity-50'
const ghostDelete = 'inline-flex min-h-11 items-center gap-1.5 rounded-lg px-3 text-sm font-semibold text-alert hover:bg-alert/10'
const primary = 'min-h-11 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-foreground hover:bg-primary-press disabled:opacity-50'

function Message({ ok, error }: { ok: string | null; error: string | null }) {
  return error ? <p role="alert" className="text-sm font-semibold text-alert">{error}</p> : <p role="status" className="text-sm">{ok}</p>
}

/** Add form shared by rules and mappings: the first field differs, category is required, the sub-category defaults to General (the app's forms). */
function AddForm({ id, title, firstLabel, firstHint, listId, options, submit, button: label }: {
  id: string; title: string; firstLabel: string; firstHint?: string; listId?: string; options?: string[]
  submit: (first: string, category: string, sub: string) => Promise<{ ok: string } | { error: string }>; button: string
}) {
  const [first, setFirst] = useState(''), [category, setCategory] = useState(''), [sub, setSub] = useState('')
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  const [busy, setBusy] = useState(false)
  async function onSubmit(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    const r = await submit(first.trim(), category.trim(), sub.trim())
    setBusy(false)
    if ('error' in r) return setMsg({ ok: null, error: r.error })
    setMsg({ ok: r.ok, error: null })
    setFirst(''); setCategory(''); setSub('')
  }
  return (
    <form onSubmit={onSubmit} className="space-y-3" aria-labelledby={`${id}-h`}>
      <h3 id={`${id}-h`} className="text-lg font-semibold">{title}</h3>
      <div className="grid gap-3 md:grid-cols-3">
        <label className="block text-sm"><span className="font-semibold">{firstLabel}</span>
          <input required value={first} onChange={(e) => setFirst(e.target.value)} list={listId} className={input} aria-describedby={firstHint ? `${id}-hint` : undefined} />
          {firstHint ? <span id={`${id}-hint`} className="text-xs text-muted-foreground">{firstHint}</span> : null}
        </label>
        <label className="block text-sm"><span className="font-semibold">Category</span><input required value={category} onChange={(e) => setCategory(e.target.value)} className={input} /></label>
        <label className="block text-sm"><span className="font-semibold">Subcategory</span><input value={sub} onChange={(e) => setSub(e.target.value)} placeholder="General" className={input} /></label>
      </div>
      {listId ? <datalist id={listId}>{options?.map((o) => <option key={o} value={o} />)}</datalist> : null}
      <button type="submit" disabled={busy} className={primary}>{label}</button>
      <Message {...msg} />
    </form>
  )
}

/** Expenses no rule categorizes, by vendor. Pick one, choose a category, see exactly what the rule would change, then save. */
function Inbox({ rules, reload, changed }: { rules: Rule[]; reload: () => void; changed: () => void }) {
  const [inbox, setInbox] = useState<{ rows: number; groups: InboxGroup[] } | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [pick, setPick] = useState<InboxGroup | null>(null)
  const [pattern, setPattern] = useState(''), [category, setCategory] = useState(''), [sub, setSub] = useState('')
  const [pv, setPv] = useState<Preview | { error: string } | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const load = useCallback(() => { void api<{ rows: number; groups: InboxGroup[] }>('GET', '/api/rules/inbox').then((r) => (r.ok ? (setInbox(r.data), setErr(null)) : setErr(r.error))) }, [])
  useEffect(load, [load])
  const categories = [...new Set(rules.map((r) => r.category).filter((c): c is string => !!c))].sort()

  // The preview follows what is typed, after a short pause. A slow answer to an earlier keystroke is dropped.
  useEffect(() => {
    if (!pattern.trim() || !category.trim()) { setPv(null); return }
    let stale = false
    const t = setTimeout(() => {
      void api<Preview>('POST', '/api/rules/preview', { pattern: pattern.trim(), category: category.trim(), subcategory: sub.trim() || 'General' }).then((r) => { if (!stale) setPv(r.ok ? r.data : { error: r.error }) })
    }, 300)
    return () => { stale = true; clearTimeout(t) }
  }, [pattern, category, sub])

  function choose(g: InboxGroup) { setPick(g); setPattern(g.pattern); setCategory(''); setSub(''); setPv(null); setMsg(null) }
  async function save(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    const res = await api<{ recategorized: number }>('POST', '/api/rules', { pattern: pattern.trim(), category: category.trim(), subcategory: sub.trim() || 'General' })
    setBusy(false)
    if (!res.ok) return setPv({ error: res.error })
    setMsg(`Added rule for '${pattern.trim()}'.${recategorized(res.data.recategorized)}`)
    setPick(null); setPv(null); load(); reload(); changed()
  }
  return (
    <section aria-labelledby="inbox-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
      <h3 id="inbox-h" className="text-lg font-semibold">Needs a category</h3>
      <p className="max-w-prose text-sm">Expenses that no rule or manual category covers, grouped by vendor, biggest first. Pick one to make a rule and see what it would change before you save.</p>
      {err ? <p role="alert" className="text-sm font-semibold text-alert">{err}</p> : null}
      {msg ? <p role="status" className="text-sm">{msg}</p> : null}
      {inbox === null ? null : inbox.groups.length ? (
        <ul className="divide-y divide-border-soft text-sm">
          {inbox.groups.map((g) => (
            <li key={g.pattern} className="flex flex-wrap items-center justify-between gap-3 py-2">
              <span><b>{g.pattern}</b>: {g.count} transaction{g.count === 1 ? '' : 's'}, {formatMoney(g.total)} <span className="text-muted-foreground">({g.sample.join('; ')})</span></span>
              <button type="button" onClick={() => choose(g)} className={button} aria-label={`Make a rule for ${g.pattern}`}>Make a rule</button>
            </li>
          ))}
        </ul>
      ) : <p className="text-sm font-semibold text-positive">Every expense has a category.</p>}
      {pick ? (
        <form onSubmit={(e) => void save(e)} className="space-y-3 rounded-xl border border-border-soft p-4" aria-label={`New rule for ${pick.pattern}`}>
          <div className="grid gap-3 md:grid-cols-3">
            <label className="block text-sm"><span className="font-semibold">Pattern</span><input required value={pattern} onChange={(e) => setPattern(e.target.value)} className={input} /><span className="text-xs text-muted-foreground">A pattern matched anywhere in the description, ignoring case.</span></label>
            <label className="block text-sm"><span className="font-semibold">Category</span><input required value={category} onChange={(e) => setCategory(e.target.value)} list="inbox-cats" className={input} /></label>
            <label className="block text-sm"><span className="font-semibold">Subcategory</span><input value={sub} onChange={(e) => setSub(e.target.value)} placeholder="General" className={input} /></label>
          </div>
          <datalist id="inbox-cats">{categories.map((c) => <option key={c} value={c} />)}</datalist>
          <div role="status" aria-live="polite" className="min-h-6 text-sm">
            {pv === null ? <span className="text-muted-foreground">Enter a category to preview the effect.</span>
              : 'error' in pv ? <span role="alert" className="font-semibold text-alert">{pv.error}</span>
              : <><span>{previewText(pv)}</span>{tooBroad(pv) ? <b className="ml-1 text-warning"> This matches {pv.matched} of {pv.total} transactions: is the pattern too short?</b> : null}</>}
          </div>
          <div className="flex gap-3">
            <button type="submit" disabled={busy || pv === null || 'error' in pv} className={primary}>Save rule</button>
            <button type="button" onClick={() => setPick(null)} className={button}>Cancel</button>
          </div>
        </form>
      ) : null}
    </section>
  )
}

function Rules({ data, reload, changed }: { data: RuleData; reload: () => void; changed: () => void }) {
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })

  async function remove(r: Rule) {
    const res = await api<{ recategorized: number }>('DELETE', `/api/rules/${r.id}`)
    if (!res.ok) return setMsg({ ok: null, error: res.error })
    setMsg({ ok: `Deleted the rule for '${r.pattern}'.${recategorized(res.data.recategorized)}`, error: null })
    reload(); changed()
  }
  return (
    <div className="space-y-6">
      <p className="max-w-prose text-sm">These rules categorize transactions by a pattern in the description. For example, every transaction containing LYFT can be Transportation &gt; Rideshare. The first rule that has a category (or a subcategory) wins; # is the order they are tried in.</p>
      <Inbox rules={data.rules} reload={reload} changed={changed} />
      {data.rules.length ? (
        <div className="max-h-[28rem] overflow-auto rounded-xl border border-border-soft">
          <Sortable rows={data.rules} th="py-2 pr-3 font-semibold" cols={[['#', (r) => data.rules.indexOf(r), 'px-3'], ['Vendor pattern', (r) => r.pattern], ['Category', (r) => r.category], ['Subcategory', (r) => r.subcategory]]}>{(sorted, head) => (
            <table className="w-full text-sm">
            <caption className="sr-only">Vendor rules, numbered in the order they are applied</caption>
            <thead className="sticky top-0 bg-card"><tr className="border-b border-border text-left">{head}<th className="py-2"><span className="sr-only">Actions</span></th></tr></thead>
            <tbody>{sorted.map((r) => (
              <tr key={r.id} className="border-b border-border-soft">
                <td className="tnum px-3 py-1 text-muted-foreground">{data.rules.indexOf(r) + 1}</td><td className="py-1 pr-3"><code>{r.pattern}</code></td><td className="py-1 pr-3">{r.category ?? '—'}</td><td className="py-1 pr-3">{r.subcategory ?? '—'}</td>
                <td className="py-1 text-right"><button type="button" onClick={() => void remove(r)} className={ghostDelete} aria-label={`Delete the rule for ${r.pattern}`}><Trash2 aria-hidden="true" className="size-4" />Delete</button></td>
              </tr>
            ))}</tbody>
          </table>
          )}</Sortable>
        </div>
      ) : <p>No vendor rules yet.</p>}
      <Message {...msg} />
      <AddForm id="rule" title="Add New Vendor Rule" firstLabel="Vendor Pattern (e.g., LYFT)" button="Add Rule"
        firstHint="A pattern matched anywhere in the description, ignoring case. Symbols such as * and . have their pattern meaning."
        submit={async (pattern, category, sub) => {
          const res = await api<{ recategorized: number }>('POST', '/api/rules', { pattern, category, subcategory: sub || 'General' })
          if (!res.ok) return { error: res.error }
          reload(); changed()
          return { ok: `Added rule for '${pattern}'.${recategorized(res.data.recategorized)}` }
        }} />
    </div>
  )
}

function Manual({ data, descriptions, reload, changed }: { data: RuleData; descriptions: string[]; reload: () => void; changed: () => void }) {
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })
  async function remove(m: Mapping) {
    const res = await api<{ recategorized: number }>('DELETE', `/api/mappings?description=${encodeURIComponent(m.description)}`)
    if (!res.ok) return setMsg({ ok: null, error: res.error })
    setMsg({ ok: `Deleted the mapping for '${m.description}'.${recategorized(res.data.recategorized)}`, error: null })
    reload(); changed()
  }
  return (
    <div className="space-y-6">
      <p className="max-w-prose text-sm">These are exact matches for specific transaction descriptions. They override any pattern-based rule.</p>
      {data.mappings.length ? (
        <div className="max-h-[28rem] overflow-auto rounded-xl border border-border-soft">
          <Sortable rows={data.mappings} th="py-2 pr-3 font-semibold" cols={[['Description', (m) => m.description, 'px-3'], ['Category', (m) => m.category], ['Subcategory', (m) => m.subcategory]]}>{(sorted, head) => (
            <table className="w-full text-sm">
            <caption className="sr-only">Manual category assignments</caption>
            <thead className="sticky top-0 bg-card"><tr className="border-b border-border text-left">{head}<th className="py-2"><span className="sr-only">Actions</span></th></tr></thead>
            <tbody>{sorted.map((m) => (
              <tr key={m.description} className="border-b border-border-soft">
                <td className="px-3 py-1 pr-3">{m.description}</td><td className="py-1 pr-3">{m.category ?? '—'}</td><td className="py-1 pr-3">{m.subcategory ?? '—'}</td>
                <td className="py-1 text-right"><button type="button" onClick={() => void remove(m)} className={ghostDelete} aria-label={`Delete the mapping for ${m.description}`}><Trash2 aria-hidden="true" className="size-4" />Delete</button></td>
              </tr>
            ))}</tbody>
          </table>
          )}</Sortable>
        </div>
      ) : <p>No manual mappings yet.</p>}
      <Message {...msg} />
      <AddForm id="map" title="Add New Manual Mapping" firstLabel="Transaction description" button="Add Manual Mapping" listId="descriptions" options={descriptions}
        firstHint="Start typing to pick one of your transactions. It must match exactly."
        submit={async (description, category, sub) => {
          if (data.mappings.some((m) => m.description === description)) return { error: `A mapping for '${description}' already exists! Delete it first to change it.` }
          const res = await api<{ recategorized: number }>('PUT', '/api/mappings', { description, category, subcategory: sub || 'General' })
          if (!res.ok) return { error: res.error }
          reload(); changed()
          return { ok: `Added mapping for '${description}'.${recategorized(res.data.recategorized)}` }
        }} />
    </div>
  )
}

function Test() {
  const [text, setText] = useState('LYFT *1 RIDE 03-25')
  const [res, setRes] = useState<{ r: TestResult } | { error: string } | null>(null)
  async function run(e: FormEvent) {
    e.preventDefault()
    const out = await api<TestResult>('GET', `/api/rules/test?description=${encodeURIComponent(text)}`)
    setRes(out.ok ? { r: out.data } : { error: out.error })
  }
  const r = res && 'r' in res ? res.r : null
  return (
    <div className="space-y-4">
      <p className="max-w-prose text-sm">Enter a transaction description to see which category and subcategory your current rules would give it.</p>
      <form onSubmit={run} className="flex flex-wrap items-end gap-3">
        <label className="block max-w-md flex-1 text-sm"><span className="font-semibold">Enter a transaction description</span><input value={text} onChange={(e) => setText(e.target.value)} className={input} /></label>
        <button type="submit" className={primary}>Test Categorization</button>
      </form>
      {res && 'error' in res ? <p role="alert" className="text-sm font-semibold text-alert">{res.error}</p> : null}
      {r ? (
        <div role="status" className="space-y-3">
          <dl className="grid max-w-xl gap-3 sm:grid-cols-3 text-sm">
            <div><dt className="font-semibold">Original Category</dt><dd>{r.original}</dd></div>
            <div><dt className="font-semibold">Enhanced Category</dt><dd>{r.category ?? '(No rule match)'}</dd></div>
            <div><dt className="font-semibold">Subcategory</dt><dd>{r.subcategory ?? '(None)'}</dd></div>
          </dl>
          <p className="text-sm">
            {r.category === null ? 'No specific rule matched this transaction. It would use the default category from your bank.'
              : r.source === 'mapping' ? 'Categorized by: a manual category mapping.' : r.source === 'rule' ? <>Categorized by: the vendor rule <code>{r.rule}</code>.</> : 'Categorized.'}
          </p>
          <h3 className="text-lg font-semibold">Similar Transactions in Your Data</h3>
          {r.similar.length ? (
            <Sortable rows={r.similar} th="py-2 pr-3 font-semibold" cols={[['Description', (s) => s.description], ['Category', (s) => s.category], ['Subcategory', (s) => s.sub_category], ['Amount', (s) => s.amount, 'text-right'], ['Date', (s) => s.date]]}>{(sorted, head) => (
              <table className="w-full text-sm">
              <caption className="sr-only">Stored transactions with a similar description</caption>
              <thead><tr className="border-b border-border text-left">{head}</tr></thead>
              <tbody>{sorted.map((s, i) => <tr key={i} className="border-b border-border-soft"><td className="py-1 pr-3">{s.description}</td><td className="py-1 pr-3">{s.category ?? '—'}</td><td className="py-1 pr-3">{s.sub_category ?? '—'}</td><td className="tnum py-1 pr-3 text-right">{formatMoney(s.amount)}</td><td className="tnum py-1">{s.date}</td></tr>)}</tbody>
            </table>
            )}</Sortable>
          ) : <p className="text-sm">No similar transactions found in your data.</p>}
        </div>
      ) : null}
    </div>
  )
}

export function CategoriesPanel({ descriptions, onChanged }: { descriptions: string[]; onChanged: () => void }) {
  const [section, setSection] = useState<(typeof SECTIONS)[number]['value']>('rules')
  const [data, setData] = useState<RuleData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const reload = useCallback(() => { void api<RuleData>('GET', '/api/rules').then((r) => (r.ok ? (setData(r.data), setError(null)) : setError(r.error))) }, [])
  useEffect(reload, [reload])

  return (
    <section aria-labelledby="cat-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
      <h2 id="cat-h" className="text-xl font-semibold">Category Management</h2>
      <p className="max-w-prose text-sm">Manage how transactions are categorized: pattern rules, exact manual assignments, and a tester. Saving a rule or mapping re-categorizes the transactions you already have.</p>
      <Segmented legend="Category management section" value={section} options={[...SECTIONS]} onChange={setSection} />
      {error ? <p role="alert" className="text-sm font-semibold text-alert">Could not load your rules: {error}</p> : null}
      {section === 'test' ? <Test /> : data === null ? (error ? null : <p role="status">Loading…</p>)
        : section === 'rules' ? <Rules data={data} reload={reload} changed={onChanged} /> : <Manual data={data} descriptions={descriptions} reload={reload} changed={onChanged} />}
    </section>
  )
}
