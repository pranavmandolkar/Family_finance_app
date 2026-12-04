// Small derived numbers for the visual layer (deltas, shares). They only reshape figures the screens already compute.

/** Percent change from `prev` to `cur`; null when there is no base to compare with (prev is 0). */
export const pctChange = (cur: number, prev: number) => (prev === 0 ? null : ((cur - prev) / Math.abs(prev)) * 100)

/** "+12.3%" / "-4.0%". The sign is always shown, so the pill never relies on colour. */
export const signedPct = (n: number) => `${n > 0 ? '+' : ''}${n.toFixed(1)}%`

/** The `n` largest entries with their share of the whole (of ALL entries, not just the shown ones). Ties by name. */
export function topShares(entries: [string, number][], n: number) {
  const total = entries.reduce((s, [, v]) => s + v, 0)
  return entries.filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, n)
    .map(([name, amount]) => ({ name, amount, share: total > 0 ? (amount / total) * 100 : 0 }))
}
