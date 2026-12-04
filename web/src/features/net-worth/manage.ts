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
