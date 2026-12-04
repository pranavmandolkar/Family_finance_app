/** A tiny trend line for a KPI card. Decoration only: the number beside it carries the meaning, so it is hidden from screen readers. */
export function Sparkline({ values, className = 'text-primary' }: { values: number[]; className?: string }) {
  if (values.length < 2) return null
  const min = Math.min(...values), max = Math.max(...values), span = max - min || 1
  const pts = values.map((v, i) => [(i / (values.length - 1)) * 100, 24 - ((v - min) / span) * 22 - 1] as const)
  const line = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ')
  return (
    <svg aria-hidden="true" viewBox="0 0 100 24" preserveAspectRatio="none" className={`h-8 w-full ${className}`}>
      <polygon points={`0,24 ${line} 100,24`} fill="currentColor" opacity="0.1" />
      <polyline points={line} fill="none" stroke="currentColor" strokeWidth="2" vectorEffect="non-scaling-stroke" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  )
}
