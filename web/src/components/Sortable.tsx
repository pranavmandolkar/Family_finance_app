import { useState, type ReactNode } from 'react'
import { ArrowDown, ArrowUp, ChevronsUpDown } from 'lucide-react'
import { nextSort, sortRows, type Sort, type Value } from '@/lib/sort'

/** Header text, the raw value to sort by (not the formatted text: "Apr 2026" must sort as a date), and extra classes for the header cell. */
export type Col<T> = [label: string, by: (row: T) => Value, className?: string]

/** The sorted rows and the header cells that control them. `th` is the class every header cell gets. */
export function useSort<T>(rows: T[], cols: Col<T>[], th: string, onSort?: () => void): { rows: T[]; head: ReactNode } {
  const [sort, setSort] = useState<Sort>(null)
  const active = cols.find(([label]) => label === sort?.col) // a column that is gone (another view or year) falls back to the original order
  const head = cols.map(([label, , extra = ''], i) => {
    const on = active?.[0] === label
    const Icon = !on ? ChevronsUpDown : sort!.desc ? ArrowDown : ArrowUp
    return (
      <th key={i} scope="col" aria-sort={!on ? 'none' : sort!.desc ? 'descending' : 'ascending'} className={`${th} ${extra}`}>
        <button type="button" onClick={() => { setSort(nextSort(on ? sort : null, label)); onSort?.() }}
          className={`inline-flex min-h-6 items-center gap-1 uppercase hover:text-foreground ${extra.includes('text-right') ? 'flex-row-reverse text-right' : 'text-left'} ${on ? 'text-foreground' : ''}`}>
          {label}<Icon aria-hidden="true" className={`size-3 shrink-0 ${on ? '' : 'opacity-40'}`} />
        </button>
      </th>
    )
  })
  return { rows: active ? sortRows(rows, active[1], sort!.desc) : rows, head }
}

/** useSort for a table that is rendered conditionally, where a hook can't go. */
export function Sortable<T>({ rows, cols, th = 'py-2 font-semibold', children }: { rows: T[]; cols: Col<T>[]; th?: string; children: (rows: T[], head: ReactNode) => ReactNode }) {
  const s = useSort(rows, cols, th)
  return children(s.rows, s.head)
}
