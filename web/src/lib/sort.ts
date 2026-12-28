export type Value = string | number | null | undefined
export type Sort = { col: string; desc: boolean } | null // null = the order the table came in

const text = new Intl.Collator('en-US', { numeric: true, sensitivity: 'base' })
const missing = (v: Value) => v == null || v === '' || Number.isNaN(v)

/** A sorted copy. Ties keep their original order, and missing values (shown as —) go last in both directions. */
export function sortRows<T>(rows: T[], by: (row: T) => Value, desc: boolean): T[] {
  return rows.map((row) => ({ row, v: by(row) })).sort(({ v: a }, { v: b }) => {
    if (missing(a) || missing(b)) return Number(missing(a)) - Number(missing(b))
    const d = typeof a === 'number' && typeof b === 'number' ? a - b : text.compare(String(a), String(b))
    return desc ? -d : d
  }).map((x) => x.row)
}

/** Each click on a header: ascending, descending, then back to the original order. */
export const nextSort = (s: Sort, col: string): Sort => (s?.col !== col ? { col, desc: false } : s.desc ? null : { col, desc: true })
