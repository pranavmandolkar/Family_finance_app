// Demo data until the API exists (Phase 2): the same synthetic fixture the golden harness uses. Never real data.
import { net_worth_inputs } from '../../../../golden/expected.json'
import type { Account, Balance } from './compute'

export const demo = net_worth_inputs.base as unknown as { accounts: Account[]; balances: Balance[] }
