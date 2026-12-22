import type { Item, Route } from './client'

// The add/edit form's state, and how it becomes the API request. Pure, so it can be tested without a browser.
export const FIRST = new Date().toISOString().slice(0, 8) + '01' // first day of this month: the app's default start
export const FREQUENCIES: Record<Route, string[]> = {
  income: ['Monthly', 'Bi-weekly', 'Weekly', 'Yearly'], payments: ['Monthly', 'Bi-weekly', 'Weekly', 'Yearly', 'Quarterly'],
  budget: ['Monthly', 'Bi-weekly', 'Weekly', 'Yearly', 'Quarterly'], adjustments: ['One-Time', 'Monthly', 'Bi-weekly', 'Weekly', 'Yearly', 'Quarterly'],
}
export const NOUN: Record<Route, string> = { income: 'Income Source', payments: 'Recurring Payment', budget: 'Budget Item', adjustments: 'One Time Adjustment' }

export type Form = {
  person: string; income_source: string; description: string; amount: string; frequency: string; category: string; sub_category: string
  payment_type: string; start_month: string; hasEnd: boolean; end_month: string
}
export const blank = (): Form => ({
  person: '', income_source: '', description: '', amount: '', frequency: 'Monthly', category: '', sub_category: '',
  payment_type: 'Fixed', start_month: FIRST, hasEnd: false, end_month: FIRST,
})
export const fromItem = (it: Item): Form => ({
  person: it.person ?? '', income_source: it.income_source ?? '', description: it.description ?? '', amount: String(it.amount), frequency: it.frequency,
  category: it.category ?? '', sub_category: it.sub_category ?? '', payment_type: it.payment_type ?? 'Fixed', start_month: it.start_month ?? FIRST,
  hasEnd: it.end_month != null, end_month: it.end_month ?? FIRST,
})


/** The request body for POST/PUT. The API applies the rules and defaults. */
export const toBody = (f: Form) => ({
  person: f.person, income_source: f.income_source, description: f.description, amount: Number(f.amount), frequency: f.frequency,
  category: f.category, sub_category: f.sub_category, payment_type: f.payment_type, start_month: f.start_month, end_month: f.hasEnd ? f.end_month : null,
})
