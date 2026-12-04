"""Compare the old app's summary with the new app's, numerically (22.0 and 22 are equal; a cent is not).

    python3 golden/compare_summary.py golden/real/summary.json golden/real/summary.ts.json

Prints every difference as  <where>: old -> new  and exits 1 if there are any. Amounts within half a cent count as equal.
"""
import json, sys


def flatten(v, path=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from flatten(x, f"{path}/{k}")
    else:
        yield path, v


def diffs(old, new):
    a, b = dict(flatten(old)), dict(flatten(new))
    for p in sorted(a.keys() | b.keys()):
        x, y = a.get(p), b.get(p)
        same = x == y or (isinstance(x, (int, float)) and isinstance(y, (int, float)) and abs(x - y) < 0.005)
        if not same:
            yield p, x, y


if __name__ == "__main__":
    bad = list(diffs(json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))))
    for p, x, y in bad:
        print(f"{p}: {'(missing)' if x is None else x} -> {'(missing)' if y is None else y}")
    print(f"{len(bad)} difference(s)" if bad else "identical")
    sys.exit(1 if bad else 0)
