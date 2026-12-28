import type { LucideIcon } from 'lucide-react'
// Form controls shared by the screens. Native elements, so keyboard and screen readers work without extra code.
type Opt<T> = { value: T; label: string }

/** Radio group styled as a segmented control (the legend is read by screen readers, not shown). */
export function Segmented<T extends string>({ legend, value, options, onChange }: {
  legend: string; value: T; options: Opt<T>[]; onChange: (v: T) => void
}) {
  return (
    <fieldset className="inline-flex flex-wrap gap-1 rounded-xl bg-border-soft p-1">
      <legend className="sr-only">{legend}</legend>
      {options.map((o) => (
        <label key={o.value} className="cursor-pointer rounded-lg transition-colors has-[:checked]:bg-card has-[:checked]:text-primary has-[:checked]:shadow-card has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-ring">
          <input type="radio" name={legend} value={o.value} checked={value === o.value} onChange={() => onChange(o.value)} className="sr-only" />
          <span className="flex min-h-11 items-center px-4 text-sm font-semibold text-charcoal has-[:checked]:text-primary">{o.label}</span>
        </label>
      ))}
    </fieldset>
  )
}

/** Tabs as cards: each choice is a card with an icon, a title and one line of what it does. A radio group underneath, so the keyboard just works. */
export function CardTabs<T extends string>({ legend, value, options, onChange }: {
  legend: string; value: T; options: (Opt<T> & { hint: string; icon: LucideIcon })[]; onChange: (v: T) => void
}) {
  return (
    <fieldset className={`grid gap-3 ${options.length === 4 ? 'sm:grid-cols-2 xl:grid-cols-4' : 'md:grid-cols-3'}`}>
      <legend className="sr-only">{legend}</legend>
      {options.map(({ icon: Icon, ...o }) => (
        <label key={o.value} className="group flex cursor-pointer items-start gap-3 rounded-2xl border border-border bg-card p-4 shadow-card transition hover:-translate-y-px hover:border-primary-tint has-[:checked]:border-primary has-[:checked]:bg-primary-soft has-[:checked]:ring-1 has-[:checked]:ring-primary has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-ring">
          <input type="radio" name={legend} value={o.value} checked={value === o.value} onChange={() => onChange(o.value)} className="sr-only" />
          <span aria-hidden="true" className="grid size-10 shrink-0 place-items-center rounded-xl bg-primary-soft text-primary group-has-[:checked]:bg-primary group-has-[:checked]:text-primary-foreground"><Icon className="size-5" /></span>
          <span><span className="block text-sm font-semibold">{o.label}</span><span className="block text-xs text-muted-foreground">{o.hint}</span></span>
        </label>
      ))}
    </fieldset>
  )
}

export function Select<T extends string | number>({ label, value, options, onChange }: {
  label: string; value: T; options: Opt<T>[]; onChange: (v: T) => void
}) {
  return (
    <label className="block text-sm">
      <span className="font-semibold">{label}</span>
      <select value={value} onChange={(e) => onChange(options.find((o) => String(o.value) === e.target.value)!.value)}
        className="mt-1 block min-h-11 w-full rounded-lg border border-input bg-card px-3">
        {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </label>
  )
}

export function DateField({ label, value, onChange, min, max }: {
  label: string; value: string; onChange: (v: string) => void; min?: string; max?: string
}) {
  return (
    <label className="block text-sm">
      <span className="font-semibold">{label}</span>
      <input type="date" value={value} min={min} max={max} onChange={(e) => onChange(e.target.value)}
        className="mt-1 block min-h-11 w-full rounded-lg border border-input bg-card px-3" />
    </label>
  )
}
