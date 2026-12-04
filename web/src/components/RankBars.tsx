import { formatMoney } from '@/lib/money'

/** A ranked list with a bar per row (name, amount, share). The numbers are written out, so the bars are decoration. */
export function RankBars({ rows, colors, fill }: { rows: { name: string; amount: number; share: number }[]; colors?: Record<string, string>; fill?: string }) {
  const max = Math.max(...rows.map((r) => r.amount), 1)
  return (
    <ol className="space-y-4">
      {rows.map((r, i) => (
        <li key={r.name}>
          <div className="flex items-baseline justify-between gap-3 text-sm">
            <span className="min-w-0 truncate font-semibold"><span className="mr-2 text-muted-foreground">{i + 1}</span>{r.name}</span>
            <span className="tnum shrink-0">{formatMoney(r.amount)} <span className="text-muted-foreground">· {r.share.toFixed(0)}%</span></span>
          </div>
          <div aria-hidden="true" className="mt-1.5 h-2 overflow-hidden rounded-full bg-border-soft">
            <div className="h-full rounded-full" style={{ width: `${(r.amount / max) * 100}%`, background: fill ?? colors?.[r.name] ?? 'var(--color-primary)' }} />
          </div>
        </li>
      ))}
    </ol>
  )
}
