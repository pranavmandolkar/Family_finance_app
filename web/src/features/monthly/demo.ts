// Demo data until the API exists (Phase 2): the synthetic fixture the golden harness uses. Never real data.
import { expenses_only } from '../../../../golden/expected.json'
import type { Expense } from '@/lib/types'

export const demo = expenses_only as unknown as Expense[]
