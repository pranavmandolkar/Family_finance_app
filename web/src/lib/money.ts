const usd = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' })
const usd0 = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 })

/** "-$157.83" (the Streamlit app showed "$-157.83"); NaN/undefined show an em dash (it showed "$nan"). */
export function formatMoney(n: number | null | undefined): string {
  return n == null || Number.isNaN(n) ? '—' : usd.format(n)
}

/** Python's f"{x:.0f}" rounds an exact tie to even (2.5 -> 2, 3.5 -> 4); Math.round/Intl round it up. Kept so totals match. */
export function roundHalfEven(n: number): number {
  const r = Math.round(n)
  return Math.abs(n % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r
}

/** Whole-dollar display used by the Net Worth screen: "$18,600", "-$1,200". */
export const formatWhole = (n: number): string => usd0.format(roundHalfEven(n) || 0)
