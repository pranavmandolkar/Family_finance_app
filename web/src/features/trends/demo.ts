// Demo data until the API exists (Phase 2): the synthetic multi-year fixture the golden harness uses. Never real data.
import { trends_inputs } from '../../../../golden/expected.json'

export const demo = trends_inputs.multi as { Date: string; Amount: number }[]
