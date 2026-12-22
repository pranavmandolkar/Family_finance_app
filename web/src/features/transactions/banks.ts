// What GET /api/banks returns, and the table the old app showed above its Merge/Rename form.
export type Combo = { bank: string; account: string; count: number; last: string; simplefin: boolean }
export type Line = { bank: string; account: string; count: number; last: string; source: 'SimpleFIN' | 'Manual' }

/**
 * One line per bank. A bank is split into accounts only when it has two or more named ones (one connection, several cards); otherwise a
 * blank-account manual row and its single synced account would show as two lines for what is one card.
 */
export function bankLines(combos: Combo[]): Line[] {
  const named = new Map<string, Set<string>>()
  for (const c of combos) if (c.account) named.set(c.bank, (named.get(c.bank) ?? new Set()).add(c.account))
  const lines = new Map<string, Line>()
  for (const c of combos) {
    const account = (named.get(c.bank)?.size ?? 0) > 1 ? c.account : ''
    const k = JSON.stringify([c.bank, account]), have = lines.get(k)
    lines.set(k, have
      ? { ...have, count: have.count + c.count, last: have.last > c.last ? have.last : c.last, source: have.source === 'SimpleFIN' || c.simplefin ? 'SimpleFIN' : 'Manual' }
      : { bank: c.bank, account, count: c.count, last: c.last, source: c.simplefin ? 'SimpleFIN' : 'Manual' })
  }
  return [...lines.values()]
}

export const comboLabel = (c: { bank: string; account: string }) => `${c.bank} / ${c.account || '—'}`

export type Sign = { account: string; negative: number; positive: number }
/** Mostly-negative spending is the signature of rows synced before the sign was fixed. Only ever flagged, never flipped on its own: an account merged in from a source that already used this app's sign would be corrupted by a blind flip. */
export const needsSignFix = (s: Sign) => s.negative > s.positive && s.negative > 0
