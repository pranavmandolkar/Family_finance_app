// Demo data until the API is running: the synthetic fixture the golden harness uses. Never real data.
import { txdetails_inputs } from '../../../../golden/expected.json'
import type { TxRow } from './compute'

export const demo = txdetails_inputs as unknown as TxRow[]
