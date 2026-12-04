/** Headline number card. `tone` colours the value, but `note` must also say what the sign means (colour is never the only cue). */
export function Kpi({ label, value, caption, tone, note }: {
  label: string; value: string; caption?: string; tone?: 'positive' | 'negative'; note?: string
}) {
  const color = tone === 'positive' ? 'text-positive' : tone === 'negative' ? 'text-negative' : 'text-primary'
  return (
    <article className="rounded-sm border border-border bg-card p-6">
      <h3 className="text-sm text-muted-foreground">{label}</h3>
      <p className={`tnum mt-1 text-3xl font-bold ${color}`}>{value}</p>
      {note ? <p className="text-sm font-semibold">{note}</p> : null}
      {caption ? <p className="text-xs text-muted-foreground">{caption}</p> : null}
    </article>
  )
}
