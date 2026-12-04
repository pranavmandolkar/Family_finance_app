// Colorblind-validated categorical palette carried over from the Streamlit app.
export const PALETTE = ['#2a78d6', '#008300', '#e87ba4', '#eda100', '#1baf7a', '#eb6834', '#4a3aa7', '#e34948']

/** Code-point order, like Python's sorted(); not localeCompare. */
export const cmp = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0)

/** Colour by sorted name so a name keeps its colour everywhere; names past the 8th get the same grey (Net Worth's rule). */
export const colorMap = (names: string[]): Record<string, string> =>
  Object.fromEntries([...new Set(names)].sort(cmp).map((n, i) => [n, PALETTE[i] ?? '#898781']))

/** For stacked charts with many categories: cycle the palette instead of greying out (segments get a white outline). */
export const cycleColors = (names: string[]): Record<string, string> =>
  Object.fromEntries([...new Set(names)].sort(cmp).map((n, i) => [n, PALETTE[i % PALETTE.length]]))
