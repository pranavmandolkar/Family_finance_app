// Demo data until the API exists (Phase 2): the synthetic fixture the golden harness uses. Never real data.
import { expenses_only, overview_inputs } from '../../../../golden/expected.json'
import type { Expense, OverviewInputs } from './compute'

export const demo = { inputs: overview_inputs.base as unknown as OverviewInputs, expenses: expenses_only as unknown as Expense[] }
export const DEMO_MONTH = { year: 2026, month: 2 } // the real app defaults to today; the demo data lives in early 2026
