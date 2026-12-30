import type { TripExpense } from './trips'

// What an expense was for on a trip. Worked out from what is already known, so only odd vendors need a hand: your own pick, then a pick for the same
// vendor, then the sub-category your rules gave, then words in the bank's description, then the category.
export const KINDS = ['Accommodation', 'Flights', 'Car rental', 'Gas & charging', 'Local transport', 'Food & drinks', 'Groceries', 'Activities', 'Shopping', 'Other'] as const
export type Kind = (typeof KINDS)[number]

const SUB: Record<string, Kind> = {
  accommodations: 'Accommodation', airfare: 'Flights', 'gas/automotive': 'Gas & charging', 'ev charging': 'Gas & charging', rideshare: 'Local transport', toll: 'Local transport',
  restaurant: 'Food & drinks', alcohol: 'Food & drinks', 'food delivery': 'Food & drinks', 'coffee shops': 'Food & drinks', grocery: 'Groceries',
  movies: 'Activities', recreational: 'Activities', 'online shopping': 'Shopping', 'department store': 'Shopping',
}
const CATEGORY: Record<string, Kind> = {
  dining: 'Food & drinks', 'food & dining': 'Food & drinks', groceries: 'Groceries', entertainment: 'Activities', transportation: 'Local transport', shopping: 'Shopping', housing: 'Accommodation',
}
// First match wins, so the order matters: "UBER EATS" is food, "HOTEL CAFE" is food, "AIRPORT PARKING" is not a flight.
const WORDS: [Kind, RegExp][] = [
  ['Car rental', /rent[- ]?a[- ]?car|car rental|\b(hertz|avis|sixt|turo)\b|budget rent|alamo rent|national car/i],
  ['Food & drinks', /restaurant|\bcafe\b|coffee|starbucks|taqueria|\btacos?\b|pizz|\bgrill|\bbbq\b|barbe[cq]ue|burger|mcdonald|chipotle|\bdiner\b|bistro|bakery|\bsnack|kitchen|sushi|ramen|brew(ery|ing|pub)|\b(bar|pub|deli|eatery)\b|cantina|steak|ice cream|creamery|donut|\bsubway\b|wendy'?s|chick-fil|dunkin|\btst\*|uber ?\*? ?eats|doordash|grubhub/i],
  ['Gas & charging', /phillips 66|\bshell\b|chevron|exxon|speedway|\blove'?s\b|allsup|racetrac|buc-ee|circle k|7-eleven|valero|conoco|sinclair|pilot travel|flying j|quiktrip|\bqt \d|maverik|sunoco|marathon petro|\b(gas|fuel)\b|chargepoint|supercharger|electrify america|\bevgo\b/i],
  ['Local transport', /\b(uber|lyft|taxi|cab|metro|transit|amtrak|shuttle|toll|tolls|tollway)\b|parking/i],
  ['Flights', /air ?lines?\b|airways|\bjetblue\b|(united|delta|american|alaska) air|southwes/i],
  ['Accommodation', /airbnb|\bvrbo\b|\b(hotel|motel|inn|resort|lodge|hostel|suites|koa|campground)\b|marriott|hilton|hyatt/i],
  ['Activities', /museum|national park|state park|\b(nps|zoo|tours?|ski|golf|gallery|monument)\b|cavern|aquarium|ticket|theat(er|re)|cinema|disney|six flags|recreation\.gov|viator|getyourguide|bowling/i],
  ['Groceries', /albertsons|kroger|wal-?mart|\bwm supercenter|safeway|whole ?f(oo)?ds|trader joe|costco whse|\bh-?e-?b\b|\baldi\b|publix|grocery|supermarket/i],
  ['Shopping', /\b(gifts?|souvenirs?|outlets?|boutique|mall)\b|amazon/i],
]
const isKind = (k: string | null): k is Kind => (KINDS as readonly (string | null)[]).includes(k)

/** `all` = every expense, newest first: a kind picked for one charge also serves the same vendor's other charges. */
export function kindOf(all: TripExpense[]): (e: TripExpense) => Kind {
  const vendor = new Map<string, Kind>()
  for (const e of all) if (isKind(e.kind) && !vendor.has(e.description)) vendor.set(e.description, e.kind)
  return (e) => {
    if (isKind(e.kind)) return e.kind
    const sub = (e.sub_category ?? '').toLowerCase(), category = (e.category ?? '').toLowerCase()
    return vendor.get(e.description) ?? SUB[sub] ?? (category === 'travel' && sub === 'car' ? 'Car rental' : undefined)
      ?? WORDS.find(([, re]) => re.test(e.description))?.[0] ?? CATEGORY[category] ?? 'Other'
  }
}
