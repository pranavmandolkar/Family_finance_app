import { ArrowDownRight, ArrowUpRight, type LucideIcon } from 'lucide-react'
import { Sparkline } from './Sparkline'

/**
 * Headline number card. `tone` colours the value, but `note` must also say what the sign means (colour is never the only cue).
 * `icon` is decoration (hidden from screen readers); the label already names the thing.
 */
export function Kpi({ label, value, caption, tone, note, icon: Icon, delta, spark }: {
  label: string; value: string; caption?: string; tone?: 'positive' | 'negative'; note?: string; icon?: LucideIcon
  /** `text` says the change in words and signs; `good` colours it (null = neither good nor bad, e.g. spending). */
  delta?: { text: string; good: boolean | null; up: boolean }; spark?: number[]
}) {
  const value$ = tone === 'positive' ? 'text-positive' : tone === 'negative' ? 'text-negative' : 'text-foreground'
  const chip = tone === 'positive' ? 'bg-positive/10 text-positive' : tone === 'negative' ? 'bg-negative/10 text-negative' : 'bg-primary-soft text-primary'
  return (
    <article className="rounded-2xl border border-border bg-card p-5 shadow-card">
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-sm font-medium text-muted-foreground">{label}</h3>
        {Icon ? <span aria-hidden="true" className={`grid size-9 shrink-0 place-items-center rounded-xl ${chip}`}><Icon className="size-[18px]" /></span> : null}
      </div>
      <p className={`tnum mt-3 text-[28px] leading-none font-bold tracking-tight ${value$}`}>{value}</p>
      {note ? <p className={`mt-3 inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ${chip}`}>{note}</p> : null}
      {delta ? (
        <p className={`mt-3 inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${delta.good === null ? 'bg-border-soft text-charcoal' : delta.good ? 'bg-positive/10 text-positive' : 'bg-negative/10 text-negative'}`}>
          {delta.up ? <ArrowUpRight aria-hidden="true" className="size-3.5" /> : <ArrowDownRight aria-hidden="true" className="size-3.5" />}{delta.text}
        </p>
      ) : null}
      {caption ? <p className="mt-2 text-xs text-muted-foreground">{caption}</p> : null}
      {spark ? <div className="mt-3"><Sparkline values={spark} className={tone === 'negative' ? 'text-negative' : tone === 'positive' ? 'text-positive' : 'text-primary'} /></div> : null}
    </article>
  )
}
