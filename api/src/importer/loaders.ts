import { parseCsv, type Table } from './csv'

// The six bank CSV formats of the Streamlit app (Expense_app.py, load_*_data), each turned into the same shape. Verified against
// golden/expected.json by loaders.test.ts. Bank conventions differ (date formats, which sign is a purchase, how returns are flagged)
// and are kept exactly; the places where the old app did something unsafe are marked "differs from the app".

export type Incoming = { date: string; description: string | null; category: string | null; amount: number; bank: string; isReturn: boolean }
export type Skipped = { line: number; reason: string }
export type Loaded = { rows: Incoming[]; skipped: Skipped[] }
export class LoadError extends Error {}

export type BankKind = 'discover' | 'old_bilt' | 'capital_one' | 'saver_one' | 'best_buy' | 'bilt'

const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/
/** pandas.to_numeric: NaN for a missing cell; for anything that is not a plain number, NaN when `coerce` and an error otherwise. */
function num(v: string | null, coerce: boolean, where: string): number {
  if (v === null) return NaN
  const t = v.trim()
  if (NUMBER.test(t)) return Number(t)
  if (coerce) return NaN
  throw new LoadError(`${where}: "${v}" is not a number.`)
}
const orZero = (n: number) => (Number.isNaN(n) ? 0 : n)

const pad = (n: number) => String(n).padStart(2, '0')
const valid = (y: number, m: number, d: number) => { const t = new Date(Date.UTC(y, m - 1, d)); return t.getUTCFullYear() === y && t.getUTCMonth() === m - 1 && t.getUTCDate() === d }
/** '%m/%d/%Y': month first, one or two digits each. */
function usDate(v: string | null): string | null {
  const m = v === null ? null : /^(\d{1,2})\/(\d{1,2})\/(\d{4})$/.exec(v.trim())
  return m && valid(+m[3], +m[1], +m[2]) ? `${m[3]}-${pad(+m[1])}-${pad(+m[2])}` : null
}
/** What pandas' general date parser reads from these files: ISO (with an optional time) or month-first slashes. */
function looseDate(v: string | null): string | null {
  const iso = v === null ? null : /^(\d{4})-(\d{2})-(\d{2})(?:[ T].*)?$/.exec(v.trim())
  return iso && valid(+iso[1], +iso[2], +iso[3]) ? `${iso[1]}-${iso[2]}-${iso[3]}` : usDate(v)
}

const need = (t: Table, cols: string[], file: string) => {
  const missing = cols.filter((c) => !t.headers.includes(c))
  if (missing.length) throw new LoadError(`${file} has no ${missing.map((c) => `"${c}"`).join(' or ')} column (found: ${t.headers.join(', ') || 'none'}).`)
}
const first = (t: Table, options: string[]) => options.find((o) => t.headers.includes(o))

type Build = (r: Record<string, string | null>, line: number) => Omit<Incoming, 'bank' | 'date'> | string // a row, or why it is skipped

function run(t: Table, bank: string, dateCol: string, parse: (v: string | null) => string | null, strictDate: boolean, build: Build): Loaded {
  const rows: Incoming[] = [], skipped: Skipped[] = []
  t.rows.forEach((r, n) => {
    const line = n + 2
    const date = parse(r[dateCol])
    if (date === null) {
      // The app stopped on a bad date in four of the formats and kept a blank date in the others. A row with no date cannot be filed
      // under a month, so those rows are skipped and reported (differs from the app).
      if (strictDate) throw new LoadError(`Line ${line}: "${r[dateCol] ?? ''}" is not a date in the format this bank uses.`)
      return void skipped.push({ line, reason: 'unreadable date' })
    }
    const built = build(r, line)
    if (typeof built === 'string') return void skipped.push({ line, reason: built })
    rows.push({ ...built, date, bank })
  })
  return { rows, skipped }
}
const noAmount = 'no usable amount' // rows whose amount the app left blank cannot be stored (differs from the app)

function discover(t: Table, file: string): Loaded {
  need(t, ['Trans. Date', 'Amount', 'Description'], file)
  return run(t, 'Discover', 'Trans. Date', usDate, true, (r, line) => {
    const amount = num(r['Amount'], false, `Line ${line}`)
    return Number.isNaN(amount) ? noAmount : { description: r['Description'], category: r['Category'] ?? null, amount, isReturn: false } // a negative amount is a credit, not flagged as a return
  })
}

function oldBilt(t: Table, file: string): Loaded {
  need(t, ['Transaction Date', 'Debit/Credit', 'Description'], file)
  return run(t, 'old_bilt', 'Transaction Date', usDate, true, (r) => {
    const v = num(r['Debit/Credit'], true, '') // old_bilt has the opposite sign convention: negative = purchase
    return Number.isNaN(v) ? noAmount : { description: r['Description'], category: r['Category'] ?? null, amount: v * -1, isReturn: v > 0 }
  })
}

function saverOne(t: Table, file: string): Loaded {
  need(t, ['Transaction Date', 'Debit', 'Credit', 'Description'], file)
  return run(t, 'Saver One', 'Transaction Date', looseDate, true, (r) => {
    const debit = orZero(num(r['Debit'], true, '')), credit = orZero(num(r['Credit'], true, '')) // blank or unreadable counts as 0, as in the app
    return { description: r['Description'], category: r['Category'] ?? null, amount: debit - credit, isReturn: credit > 0 }
  })
}

function bestBuy(t: Table, file: string): Loaded {
  need(t, ['Transaction Date', 'Debit/Credit', 'Description'], file)
  return run(t, 'Best Buy', 'Transaction Date', usDate, true, (r) => {
    const v = num(r['Debit/Credit'] === null ? null : r['Debit/Credit'].replace(/[$,]/g, ''), true, '') // "$1,234.56" -> 1234.56
    return Number.isNaN(v) ? noAmount : { description: r['Description'], category: r['Category'] ?? null, amount: v, isReturn: v < 0 }
  })
}

function bilt(t: Table, file: string): Loaded {
  need(t, ['Transaction Date', 'Amount', 'Description'], file)
  return run(t, 'Bilt', 'Transaction Date', looseDate, true, (r) => {
    const amount = orZero(num(r['Amount'], true, ''))
    return { description: r['Description'], category: r['Category'] ?? null, amount, isReturn: amount < 0 }
  })
}

/**
 * Capital One exports vary, so the app looks for the first column with a known name. Kept: the name lists, Debit - Credit, "return" meaning
 * an equal debit and credit, only-credit files keeping their positive amounts. Differs from the app: with no date column it dated every row
 * "now", and with no amount column it used the first numeric column (a card number) or zeros; both are refused here instead.
 */
function capitalOne(t: Table, file: string): Loaded {
  if (!t.rows.length) return { rows: [], skipped: [] }
  const dateCol = first(t, ['Transaction Date', 'Trans Date', 'Date', 'Posted Date', 'Transaction_Date'])
  if (!dateCol) throw new LoadError(`${file} has no date column (expected one of Transaction Date, Trans Date, Date, Posted Date). Found: ${t.headers.join(', ')}.`)
  const debit = first(t, ['Debit', 'Debit Amount', 'Amount']), credit = first(t, ['Credit', 'Credit Amount', 'Payment'])
  if (!debit && !credit) throw new LoadError(`${file} has no amount column (expected Debit, Debit Amount, Amount, Credit, Credit Amount or Payment). Found: ${t.headers.join(', ')}.`)
  const desc = first(t, ['Description', 'Desc', 'Transaction Description', 'Merchant', 'Merchant Name'])
  const cat = first(t, ['Category', 'Transaction Category', 'Type'])
  return run(t, 'Capital One', dateCol, looseDate, false, (r) => {
    const d = debit ? orZero(num(r[debit], true, '')) : 0, c = credit ? orZero(num(r[credit], true, '')) : 0
    const both = !!debit && !!credit
    return {
      description: desc ? r[desc] : `Transaction from ${file}`, category: cat ? r[cat] : 'Uncategorized',
      amount: both ? d - c : debit ? d : c, isReturn: both && d > 0 && c > 0 && d === c,
    }
  })
}

const KINDS: Record<BankKind, { folder: string; sep: ',' | '\t'; load: (t: Table, file: string) => Loaded; label: string }> = {
  discover: { folder: 'discover', sep: ',', load: discover, label: 'Discover' },
  old_bilt: { folder: 'old_bilt', sep: ',', load: oldBilt, label: 'old_bilt' },
  capital_one: { folder: 'Venture_X', sep: ',', load: capitalOne, label: 'Capital One' },
  saver_one: { folder: 'Saver_one', sep: ',', load: saverOne, label: 'Saver One' },
  best_buy: { folder: 'BestBuy', sep: '\t', load: bestBuy, label: 'Best Buy' },
  bilt: { folder: 'Bilt', sep: ',', load: bilt, label: 'Bilt' },
}
export const BANKS = Object.entries(KINDS).map(([kind, v]) => ({ kind: kind as BankKind, label: v.label }))

/** Read one uploaded file. Throws LoadError (or CsvError) with a message fit to show the person. */
export function loadBankFile(kind: BankKind, text: string, fileName: string): Loaded {
  const k = KINDS[kind]
  return k.load(parseCsv(text, k.sep), fileName)
}
