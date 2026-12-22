import { expect, test } from 'vitest'
import golden from '../../../../golden/expected.json'
import { formatWhole } from '@/lib/money'
import { PALETTE } from '@/lib/palette'
import { netWorth, TOTAL_COLOR, type Account, type Balance } from './compute'

// Replays the Python app's recorded output (golden/expected.json) against the TypeScript port.
type Op = [string, unknown[], Record<string, unknown>]
const G = golden as unknown as Record<string, unknown>
const inputs = G.net_worth_inputs as Record<string, { accounts: Account[]; balances: Balance[] }>
const ops = (section: string, name: string) => (G[section] as Op[]).filter((o) => o[0] === name)
const day = (s: unknown) => String(s).slice(0, 10)
const money = (s: unknown) => String(s).replace('$-', '-$') // the old app printed "$-1,200"; the port prints "-$1,200"

const CASES: [string, string, 'Monthly' | 'Yearly', string][] = [
  ['base', 'net_worth_monthly', 'Monthly', 'base monthly'], ['base', 'net_worth_yearly', 'Yearly', 'base yearly'],
  ['edge', 'net_worth_edge_monthly', 'Monthly', 'edge monthly'], ['edge', 'net_worth_edge_yearly', 'Yearly', 'edge yearly'],
  ['zero', 'net_worth_zero_total', 'Monthly', 'zero total'],
]

// The colours are a presentation choice (the app's old palette is replaced), so what is checked is the assignment: the same name gets the
// same slot of the palette. Old hex -> slot -> new hex.
const OLD = ['#2a78d6', '#008300', '#e87ba4', '#eda100', '#1baf7a', '#eb6834', '#4a3aa7', '#e34948']
const restyle = (m: unknown) => Object.fromEntries(Object.entries(m as Record<string, string>).map(([k, v]) => [k, OLD.includes(v) ? PALETTE[OLD.indexOf(v)] : v === '#FFB000' ? TOTAL_COLOR : v]))

test.each(CASES)('%s matches golden %s (%s)', (input, section, freq) => {
  const r = netWorth(inputs[input].accounts, inputs[input].balances, freq)!
  const metrics = ops(section, 'st.metric').map((o) => money(o[1][1]))
  expect([formatWhole(r.kpis.total), formatWhole(r.kpis.invest), formatWhole(r.kpis.retirement)]).toEqual(metrics)
  expect(ops(section, 'st.caption').map((o) => o[1][0])).toEqual([r.kpis.investCaption, r.kpis.retirementCaption])

  const dims = [['bank_name', r.breakdown.bank, r.colors.bank], ['account_type', r.breakdown.type, r.colors.type], ['owner', r.breakdown.owner, r.colors.owner]] as const
  const pies = ops(section, 'px.pie'), tables = ops(section, 'st.dataframe')
  dims.forEach(([col, slices, colors], i) => {
    expect(slices.map((s) => [s.name, s.balance])).toEqual((pies[i][1][0] as Record<string, unknown>[]).map((p) => [p[col], p['balance']]))
    expect(colors).toEqual(restyle(pies[i][2].color_discrete_map))
    expect(slices.map((s) => formatWhole(s.balance))).toEqual((tables[i][1][0] as Record<string, unknown>[]).map((t) => money(t['Balance'])))
  })

  const [line] = ops(section, 'px.line'), [bar] = ops(section, 'px.bar')
  expect(r.trend.map((p) => [p.owner, p.period, p.balance])).toEqual((line[1][0] as Record<string, unknown>[]).map((p) => [p.owner, day(p.period), p.balance]))
  expect(r.byType.map((p) => [p.account_type, p.period, p.balance])).toEqual((bar[1][0] as Record<string, unknown>[]).map((p) => [p.account_type, day(p.period), p.balance]))
  // Intended fix: the app also gave blank owners/types a phantom "nan" colour slot, which could shift real names' colours
  // in the trend charts away from their pie colours. The port leaves the slot out.
  const noNan = (m: unknown) => Object.fromEntries(Object.entries(m as Record<string, string>).filter(([k]) => k !== 'nan'))
  expect(r.colors.trendOwner).toEqual(restyle(noNan(line[2].color_discrete_map)))
  expect(r.colors.trendType).toEqual(restyle(noNan(bar[2].color_discrete_map)))
})

test('empty input shows the empty state', () => {
  expect(ops('net_worth_empty', 'st.info')).toHaveLength(1)
  expect(netWorth([], [], 'Monthly')).toBeNull()
})
