import type { TripData, TripExpense } from './trips'

const x = (id: string, date: string, description: string, category: string, amount: number, trip_id: string | null = 'demo'): TripExpense => ({ id, date, description, category, sub_category: null, amount, friend: false, exact: false, trip_id, kind: null, full: amount, shared: false, paid_by: null, repaid: 0 })
export const demo: TripData = {
  trips: [{ id: 'demo', name: 'Sample trip', start: '2026-02-12', end: '2026-02-15', family: null, people: null, payments: [] }],
  expenses: [x('4', '2026-02-15', 'SAMPLE CAFE', 'Food & Dining', 24.5), x('3', '2026-02-13', 'SAMPLE BISTRO', 'Food & Dining', 86), x('2', '2026-02-12', 'SAMPLE HOTEL', 'Travel', 540), x('1', '2026-01-08', 'SAMPLE AIRLINES', 'Travel', 310)],
}
