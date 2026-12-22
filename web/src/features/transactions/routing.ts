// What GET /api/simplefin/accounts returns, the edits made on screen, and what saving them sends.
export type Acct = { id: string; name: string; org: string; custom_bank: string; net_worth: boolean; transactions: boolean; stale: boolean }
export type Draft = Pick<Acct, 'net_worth' | 'transactions' | 'custom_bank'>
export type Change = { id: string } & Partial<Draft>

const same = (a: Acct, d: Draft) => a.net_worth === d.net_worth && a.transactions === d.transactions && a.custom_bank === d.custom_bank.trim()

/** Only the fields that differ, for only the accounts that changed. */
export function changes(accts: Acct[], drafts: Record<string, Draft>): Change[] {
  return accts.flatMap((a) => {
    const d = drafts[a.id]
    if (!d || same(a, d)) return []
    return [{ id: a.id,
      ...(d.net_worth !== a.net_worth ? { net_worth: d.net_worth } : {}),
      ...(d.transactions !== a.transactions ? { transactions: d.transactions } : {}),
      ...(d.custom_bank.trim() !== a.custom_bank ? { custom_bank: d.custom_bank.trim() } : {}) }]
  })
}

/** What saving deletes right now (turning a switch on deletes nothing; it is filled in by the sync that follows). */
export function removals(accts: Acct[], drafts: Record<string, Draft>): string[] {
  return accts.flatMap((a) => {
    const d = drafts[a.id], out: string[] = []
    if (d && a.net_worth && !d.net_worth) out.push(`${a.name}: its Net Worth entry and balances`)
    if (d && a.transactions && !d.transactions) out.push(`${a.name}: its synced transactions`)
    return out
  })
}
