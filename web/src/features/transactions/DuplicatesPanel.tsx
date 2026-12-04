import { useEffect, useState } from 'react'
import { api } from './rules'
import { defaultChoice, idsToDelete, PAGE, rowLabel, type Choice, type Pair } from './duplicates'

export function DuplicatesPanel({ onChanged }: { onChanged: () => void }) {
  const [days, setDays] = useState(2)
  const [pairs, setPairs] = useState<Pair[] | null>(null)
  const [choices, setChoices] = useState<Record<string, Choice>>({})
  const [page, setPage] = useState(0)
  const [msg, setMsg] = useState<{ ok: string | null; error: string | null }>({ ok: null, error: null })

  const [tick, setTick] = useState(0) // bump to look again
  useEffect(() => {
    let live = true
    void api<Pair[]>('GET', `/api/duplicates?window=${days}`).then((r) => {
      if (!live) return
      if (!r.ok) return setMsg({ ok: null, error: r.error })
      setPairs(r.data); setChoices({}); setPage(0)
    })
    return () => { live = false }
  }, [days, tick])

  const pages = Math.max(1, Math.ceil((pairs?.length ?? 0) / PAGE))
  const current = Math.min(page, pages - 1)
  const shown = (pairs ?? []).slice(current * PAGE, (current + 1) * PAGE)

  async function apply() {
    const ids = idsToDelete(shown, choices)
    const r = await api<{ deleted: number }>('POST', '/api/transactions/delete', { ids })
    if (!r.ok) return setMsg({ ok: null, error: r.error })
    setMsg({ ok: `Deleted ${r.data.deleted} row${r.data.deleted === 1 ? '' : 's'}.`, error: null })
    setTick((t) => t + 1)
    if (r.data.deleted) onChanged()
  }

  return (
    <details className="rounded-xl border border-border px-4 py-1">
      <summary className="min-h-11 cursor-pointer text-sm font-semibold">Possible Duplicate Transactions (review before deleting)</summary>
      <div className="mt-3 space-y-4">
        <p className="max-w-prose text-sm">Same description and amount, posted within a few days of each other. Often the same real charge counted twice (a manual upload and a bank sync covering the same dates), or a purchase and its full refund. Nothing is deleted until you choose a row and apply. A wider window finds refunds that trail further behind, with more unrelated repeat purchases.</p>
        <label className="block max-w-xs text-sm">
          <span className="font-semibold">Look for matches within {days} day{days === 1 ? '' : 's'}</span>
          <input type="range" min={1} max={14} value={days} onChange={(e) => setDays(Number(e.target.value))} className="mt-1 block min-h-11 w-full" />
        </label>
        {msg.error ? <p role="alert" className="text-sm font-semibold text-alert">{msg.error}</p> : <p role="status" className="text-sm">{msg.ok}</p>}
        {pairs === null ? (msg.error ? null : <p role="status">Looking…</p>) : !pairs.length ? <p className="text-sm">No likely duplicates found.</p> : (
          <>
            <p role="status" className="text-sm">{pairs.length} candidate pair{pairs.length === 1 ? '' : 's'} found{pages > 1 ? `, page ${current + 1} of ${pages}` : ''}.</p>
            {shown.map((p) => {
              const id = p.a.id + p.b.id, value = choices[id] ?? defaultChoice(p)
              const opts: [Choice, string][] = [['keep', 'Keep both'], ['a', `Delete: ${rowLabel(p.a)}`], ['b', `Delete: ${rowLabel(p.b)}`]]
              return (
                <fieldset key={id} className="space-y-1">
                  <legend className="text-sm font-semibold">{p.a.description} — {Math.abs(p.a.amount).toFixed(2)}</legend>
                  {opts.map(([v, label]) => (
                    <label key={v} className="flex min-h-11 items-center gap-3 text-sm">
                      <input type="radio" name={id} checked={value === v} onChange={() => setChoices({ ...choices, [id]: v })} className="size-5 accent-primary" />
                      {label}
                    </label>
                  ))}
                </fieldset>
              )
            })}
            <div className="flex flex-wrap items-center gap-3">
              <button type="button" onClick={() => void apply()} className="min-h-11 rounded-sm bg-primary px-4 text-sm font-semibold text-primary-foreground">Apply selected deletions</button>
              {pages > 1 ? (
                <>
                  <button type="button" disabled={current === 0} onClick={() => setPage(current - 1)} className="min-h-11 rounded-sm border border-input px-4 text-sm font-semibold disabled:opacity-50">Previous</button>
                  <button type="button" disabled={current >= pages - 1} onClick={() => setPage(current + 1)} className="min-h-11 rounded-sm border border-input px-4 text-sm font-semibold disabled:opacity-50">Next</button>
                </>
              ) : null}
            </div>
          </>
        )}
      </div>
    </details>
  )
}
