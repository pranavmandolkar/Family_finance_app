// What GET /api/net-worth/manage returns, and the small rules the Manage screen shows from it.
export type Acct = { id: string; bank_name: string; account_type: string; account_name: string; owner: string; source: string; simplefin_account_id: string | null; last_month: string | null; last_balance: number | null }
export type Bal = { id: string; account_id: string; month: string; balance: number }
export type Lists = { bank_names: string[]; account_types: string[]; owners: string[] }
export type Manage = { fields: Lists; accounts: Acct[]; balances: Bal[] }

const monthName = (m: string) => new Date(`${m}T00:00:00Z`).toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' })

export const accountLabel = (a: Pick<Acct, 'bank_name' | 'account_name'>) => `${a.bank_name} - ${a.account_name}`
export const sourceLabel = (a: Pick<Acct, 'source'>) => (a.source === 'simplefin' ? 'SimpleFIN' : 'Manual')
/** Which accounts are overdue for an entry shows at a glance. */
export const lastEntered = (a: Pick<Acct, 'last_month'>) => (a.last_month ? monthName(a.last_month) : 'No entries yet')
/** The balance already saved for this account and month ('YYYY-MM'), to pre-fill the form; null when there is none. */
export const savedBalance = (balances: Bal[], accountId: string, month: string) => balances.find((b) => b.account_id === accountId && b.month.slice(0, 7) === month)?.balance ?? null
export const thisMonth = (now = new Date()) => `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}`
export const monthLabel = monthName

/** The name without a trailing account number ("... RETIREMENT (1177727258)" and "... RETIREMENT" are one name). */
const baseName = (n: string) => n.toLowerCase().replace(/\s*\(?[#*x.\s-]*\d{3,}\)?\s*$/, '').trim()
/**
 * Groups of accounts that look like one account counted twice: same bank, same name apart from a trailing number, and the same latest month and balance.
 * The one with the longest name is kept (it carries the bank's own account number); the rest are `extra`. A zero or missing balance proves nothing, so it never matches.
 */
export function duplicateAccounts(accounts: Acct[]): { keep: Acct; extra: Acct[] }[] {
  const groups = new Map<string, Acct[]>()
  for (const a of accounts) {
    if (!a.last_balance || !a.last_month) continue
    const k = [a.bank_name, baseName(a.account_name), a.last_month, a.last_balance].join('|')
    groups.set(k, [...(groups.get(k) ?? []), a])
  }
  return [...groups.values()].filter((g) => g.length > 1).map((g) => {
    const [keep, ...extra] = [...g].sort((x, y) => y.account_name.length - x.account_name.length || (x.id < y.id ? -1 : 1))
    return { keep: keep!, extra }
  })
}
