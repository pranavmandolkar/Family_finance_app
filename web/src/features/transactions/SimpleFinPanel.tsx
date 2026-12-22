import { useEffect, useState } from 'react'
import { RoutingPanel } from './RoutingPanel'

type Status = { at: string; ok: boolean; error?: string; accounts?: number; added?: number; warnings?: string[] }
type Stale = { id: string; name: string; org: string }
type State = { linked: boolean; status: Status | null; stale: Stale[] }

/** Shows when the bank sync (the Worker's Cron Trigger) last ran and how it went, so a failing sync is never silent. Hidden when not linked. */
export function SimpleFinPanel({ onSynced }: { onSynced: () => void }) {
  const [state, setState] = useState<State | null>(null)
  const [busy, setBusy] = useState(false)
  const [tick, setTick] = useState(0)

  useEffect(() => {
    fetch('/api/simplefin/status').then((r) => (r.ok ? r.json() : null)).then(setState, () => setState(null))
  }, [tick])

  async function syncNow() {
    setBusy(true)
    await fetch('/api/simplefin/sync', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }).catch(() => null)
    setBusy(false)
    setTick((t) => t + 1)
    onSynced()
    window.dispatchEvent(new Event('ff:synced')) // the app-wide status banner re-checks
  }

  async function remove(id: string) {
    setBusy(true)
    await fetch('/api/simplefin/accounts/remove', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id }) }).catch(() => null)
    setBusy(false)
    setTick((t) => t + 1)
  }

  if (!state?.linked) return null
  const s = state.status
  return (
    <section aria-labelledby="sf-h" className="space-y-3 rounded-2xl border border-border bg-card p-6 shadow-card">
      <div className="flex flex-wrap items-center justify-between gap-3"> {/* the button lives up here: below the account lists it was several screens down */}
        <h2 id="sf-h" className="text-xl font-semibold">Bank sync (SimpleFIN)</h2>
        <button type="button" disabled={busy} onClick={() => void syncNow()} className="min-h-11 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-foreground hover:bg-primary-press disabled:opacity-50">
          {busy ? 'Syncing…' : 'Sync now'}
        </button>
      </div>
      <p role="status" className={`text-sm ${s && !s.ok ? 'font-semibold text-alert' : ''}`}>
        {!s ? 'It has not run yet. It runs every 6 hours.'
          : s.ok ? `Last synced ${new Date(s.at).toLocaleString()}: ${s.accounts} account${s.accounts === 1 ? '' : 's'}, ${s.added} transaction${s.added === 1 ? '' : 's'} written.`
            : `The last sync (${new Date(s.at).toLocaleString()}) failed: ${s.error} Your data is as of the last good sync.`}
      </p>
      {s?.warnings?.length ? <ul className="list-disc pl-6 text-sm">{s.warnings.map((w) => <li key={w}>{w}</li>)}</ul> : null}
      {state.stale.length ? (
        <div className="space-y-2">
          <p className="max-w-prose text-sm">SimpleFIN no longer reports these accounts (likely left over from an earlier connection). Removing one deletes its Net Worth entry and balances, but not its transactions.</p>
          {state.stale.map((a) => (
            <div key={a.id} className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border-soft p-3 text-sm">
              <span><b>{a.org}</b>: {a.name}</span>
              <button type="button" disabled={busy} onClick={() => void remove(a.id)} aria-label={`Remove ${a.org} ${a.name}`}
                className="min-h-11 rounded-lg px-3 font-semibold text-alert hover:bg-alert/10 disabled:opacity-50">Remove</button>
            </div>
          ))}
        </div>
      ) : null}
      <RoutingPanel onSaved={() => { setTick((t) => t + 1); onSynced() }} />
    </section>
  )
}
