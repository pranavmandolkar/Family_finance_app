// Demo data until the API exists (Phase 2): the synthetic fixture the golden harness uses. Never real data.
import { expenses_only } from '../../../../golden/expected.json'
import type { Txn } from '@/lib/types'

export const demo = expenses_only as unknown as Txn[]
export const DEMO_TODAY = '2026-02-20' // presets count back from "today"; the demo data lives in early 2026
