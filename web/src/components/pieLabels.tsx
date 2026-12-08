import { onColor, sliceLabel } from '@/lib/visuals'

// Percent labels for donut slices. Recharts hands each label its slice geometry; these draw the text.
type P = { cx?: number; cy?: number; x?: number; y?: number; midAngle?: number; innerRadius?: number; outerRadius?: number; percent?: number; fill?: string } // Recharts types every field optional
const RAD = Math.PI / 180

/** Just outside the ring, in the page's text colour (always readable on the white card). */
export function outsideLabel({ cx = 0, x = 0, y = 0, percent = 0 }: P) {
  const t = sliceLabel(percent)
  return t ? <text x={x} y={y} textAnchor={x > cx ? 'start' : 'end'} dominantBaseline="central" className="tnum fill-foreground text-xs font-semibold">{t}</text> : null
}

/** In the middle of the ring, in white or dark text to suit the slice colour. Only for slices wide enough to hold it (8%+). */
export function insideLabel({ cx = 0, cy = 0, midAngle = 0, innerRadius = 0, outerRadius = 0, percent = 0, fill }: P) {
  if (percent < 0.08) return null
  const r = (innerRadius + outerRadius) / 2
  return <text x={cx + r * Math.cos(-midAngle * RAD)} y={cy + r * Math.sin(-midAngle * RAD)} textAnchor="middle" dominantBaseline="central" fill={onColor(fill ?? '#000000')} className="tnum text-[11px] font-semibold">{sliceLabel(percent)}</text>
}
