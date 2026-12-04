// Demo data until the API exists (Phase 2): the synthetic fixture the golden harness uses. Never real data.
import { comparison_inputs } from '../../../../golden/expected.json'
import type { Txn } from '@/lib/types'

export const demo = comparison_inputs.hist.map((r) => ({ ...r, Sub_Category: null })) as Txn[]
