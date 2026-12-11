import { useEffect, useState } from 'react'
import { formatMoney } from '@/lib/money'
import { api } from '../transactions/rules'
import { Danger } from './ManagePanel'
import { accountLabel, duplicateAccounts, type Manage } from './manage'

/** Above both Net Worth tabs: the same account listed twice is counted twice in the total. The fix is the per-account switch, which also stops the next sync bringing it back. */
export function DuplicateWarning({ version, onFixed }: { version: number; onFixed: () => void }) {
  const [accounts, setAccounts] = useState<Manage['accounts']>([])
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    let live = true
    void api<Manage>('GET', '/api/net-worth/manage').then((r) => { if (live && r.ok) setAccounts(r.data.accounts) }) // demo mode / offline: no warning
    return () => { live = false }
  }, [version])
  const dups = duplicateAccounts(accounts)
  if (!dups.length) return null
  return (
    <div role="alert" className="space-y-3 rounded-xl border border-warning/30 bg-warning/10 p-4 text-sm">
      <p><b className="text-warning">Possible duplicate account.</b> Each pair below has the same bank, name and balance, so it is probably one account listed twice and counted twice in your net worth.</p>
      {err ? <p className="font-semibold text-alert">{err}</p> : null}
      <ul className="space-y-2">
        {dups.flatMap(({ keep, extra }) => extra.map((x) => (
          <li key={x.id} className="space-y-1">
            <p><b>{accountLabel(x)}</b> and <b>{accountLabel(keep)}</b>: {formatMoney(x.last_balance ?? 0)} each.</p>
            {x.simplefin_account_id
              ? <Danger label="Stop counting this copy" busy={busy}
                  ask={`Stop counting "${x.account_name}" and delete its row and balances? The other copy stays, and later syncs will not bring this one back.`}
                  onConfirm={() => { setBusy(true); setErr(null); void api('PUT', '/api/simplefin/routing', { changes: [{ id: x.simplefin_account_id, net_worth: false }] }).then((r) => { setBusy(false); if (r.ok) onFixed(); else setErr(r.error) }) }} />
              : <p className="text-muted-foreground">This one is a manual entry; delete or merge it under Manage Accounts.</p>}
          </li>
        )))}
      </ul>
    </div>
  )
}
