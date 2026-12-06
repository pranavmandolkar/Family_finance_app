// Categorical palette, validated with the dataviz validator (light surface): lightness band, chroma, colour-blind separation (worst adjacent
// pair 10.2 deutan), normal-vision separation and 3:1 contrast all pass. Assigned in this fixed order, never cycled by rank.
export const PALETTE = ['#4f46e5', '#d97706', '#0d9488', '#e11d48', '#0284c7', '#c2410c', '#7c3aed', '#16a34a']

/** Code-point order, like Python's sorted(); not localeCompare. */
export const cmp = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0)

/** Colour by sorted name so a name keeps its colour everywhere; names past the 8th get the same grey (Net Worth's rule). */
export const colorMap = (names: string[]): Record<string, string> =>
  Object.fromEntries([...new Set(names)].sort(cmp).map((n, i) => [n, PALETTE[i] ?? '#898781']))

// The same 8 plus 4 more (fuchsia, olive, brown, cyan), validated together: lightness band, chroma, CVD ΔE 10.2, normal-vision floor 24, 3:1 contrast all pass.
// For charts that must show every category (stacked bars, the pie). Net Worth keeps the 8-colour rule above.
const PALETTE_12 = [...PALETTE, '#c026d3', '#65a30d', '#854d0e', '#0891b2']

/** For charts with many categories: 12 distinct colours before it wraps (a 9th category used to repeat the 1st: Dining and Transportation were both blue). */
export const cycleColors = (names: string[]): Record<string, string> =>
  Object.fromEntries([...new Set(names)].sort(cmp).map((n, i) => [n, PALETTE_12[i % PALETTE_12.length]]))
