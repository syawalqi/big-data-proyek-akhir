import csv, collections, math, re

P = "/home/galih/Projects/SEM 7/Big Data/data/poi_full.csv"

rows = []
with open(P, encoding='utf-8') as f:
    r = csv.reader(f); next(r)
    for t, oid, name, k, v, la, lo in r:
        rows.append((t, name, k, v, float(la), float(lo)))

n = len(rows)
print("rows:", n)

# ---- 1) label distribution ----
kv = collections.Counter((r[2], r[3]) for r in rows)
print("distinct (key,value) pairs:", len(kv))
cum = 0
for i, (kvp, c) in enumerate(kv.most_common(), 1):
    cum += c
    if cum >= n * 0.90:
        print(f"classes covering 90% of rows: {i}")
        break
cum = 0
for i, (kvp, c) in enumerate(kv.most_common(), 1):
    cum += c
    if cum >= n * 0.95:
        print(f"classes covering 95% of rows: {i}")
        break
rare100 = [c for c in kv.values() if c < 100]
print(f"classes with <100 rows: {len(rare100)} covering {sum(rare100)} rows")
perkey = collections.defaultdict(collections.Counter)
for r in rows: perkey[r[2]][r[3]] += 1
print("distinct values per key:", dict(sorted((k, len(c)) for k, c in perkey.items())))
print("top 25 labels:")
for (k, v), c in kv.most_common(25):
    print(f"  {c:>6}  {k}={v}")

# ---- 2) name quality ----
empty = sum(1 for r in rows if not r[1].strip())
caps = sum(1 for r in rows if r[1].strip() and r[1] == r[1].upper() and any(ch.isalpha() for ch in r[1]))
digit = sum(1 for r in rows if any(ch.isdigit() for ch in r[1]))
nonlat = sum(1 for r in rows if any(ord(ch) > 0x3000 for ch in r[1]))
print(f"names: empty {empty} ({empty/n:.0%}) | ALLCAPS {caps} ({caps/n:.1%}) | has digit {digit} ({digit/n:.1%}) | non-latin chars {nonlat} ({nonlat/n:.2%})")

named_by_key = collections.defaultdict(lambda: [0, 0])
for r in rows:
    named_by_key[r[2]][0] += 1
    if r[1].strip(): named_by_key[r[2]][1] += 1
topkeys = [k for k, c in perkey.items()]
print("named rate per key:", {k: f"{named_by_key[k][1]}/{named_by_key[k][0]}" for k in ['amenity','shop','tourism','leisure','office','craft','emergency','healthcare']})

# ---- 3) duplicate candidates: same norm name within 75m ----
def norm(s): return re.sub(r"\s+", " ", s.strip().lower())

named = [(i, norm(r[1]), r[0], r[2], r[3], r[4], r[5]) for i, r in enumerate(rows) if r[1].strip()]
print("named rows:", len(named))

def cell(la, lo): return (int(la / 0.002), int(lo / 0.002))

grid = collections.defaultdict(list)
for i, nm, t, k, v, la, lo in named:
    cx, cy = cell(la, lo)
    grid[(nm, cx, cy)].append((i, t, k, v, la, lo))

def dist_m(a, b):
    dla = (a[0]-b[0]) * 111320
    dlo = (a[1]-b[1]) * 111320 * math.cos(math.radians((a[0]+b[0])/2))
    return math.hypot(dla, dlo)

pairs = []
for (nm, cx, cy), items in grid.items():
    for i in range(len(items)):
        for j in range(i+1, len(items)):
            a, b = items[i], items[j]
            if dist_m((a[4], a[5]), (b[4], b[5])) <= 75:
                pairs.append((a, b))
    for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
        nb = grid.get((nm, cx+dx, cy+dy))
        if not nb: continue
        for a in items:
            for b in nb:
                if dist_m((a[4], a[5]), (b[4], b[5])) <= 75:
                    pairs.append((a, b))

involved = set()
combos = collections.Counter()
same_kv = 0
for a, b in pairs:
    involved.add(a[0]); involved.add(b[0])
    combos[tuple(sorted([a[1], b[1]]))] += 1
    if (a[2], a[3]) == (b[2], b[3]):
        same_kv += 1
print(f"duplicate candidate pairs (<=75m, same name): {len(pairs)}")
print(f"rows involved: {len(involved)} ({len(involved)/n:.1%} of all rows)")
print(f"pairs with identical key=value too: {same_kv}")
print("pair type combos:", dict(combos.most_common(8)))
print("sample pairs:")
seen = set()
shown = 0
for a, b in pairs:
    sig = (a[0], b[0])
    if sig in seen: continue
    seen.add(sig)
    print(f"  [{a[1]} + {b[1]}]  '{rows[a[0]][1]}' ({a[2]}={a[3]})  <->  '{rows[b[0]][1]}' ({b[2]}={b[3]})")
    shown += 1
    if shown >= 8: break
