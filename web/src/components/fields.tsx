// Form controls shared by the screens. Native elements, so keyboard and screen readers work without extra code.
type Opt<T> = { value: T; label: string }

/** Radio group styled as a segmented control (the legend is read by screen readers, not shown). */
export function Segmented<T extends string>({ legend, value, options, onChange }: {
  legend: string; value: T; options: Opt<T>[]; onChange: (v: T) => void
}) {
  return (
    <fieldset className="inline-flex rounded-sm border border-input">
      <legend className="sr-only">{legend}</legend>
      {options.map((o) => (
        <label key={o.value} className="cursor-pointer has-[:checked]:bg-primary has-[:checked]:text-primary-foreground has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-ring">
          <input type="radio" name={legend} value={o.value} checked={value === o.value} onChange={() => onChange(o.value)} className="sr-only" />
          <span className="flex min-h-11 items-center px-4 text-sm font-semibold">{o.label}</span>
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
        className="mt-1 block min-h-11 w-full rounded-sm border border-input bg-card px-3">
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
        className="mt-1 block min-h-11 w-full rounded-sm border border-input bg-card px-3" />
    </label>
  )
}
