import csv, collections, math, re

BASE = "/home/galih/Projects/SEM 7/Big Data/data/training/"

def load(name):
    rows = []
    with open(BASE + name, encoding='utf-8') as f:
        r = csv.reader(f); hdr = next(r)
        for row in r:
            rows.append(row)
    return hdr, rows

hdr_t, train = load('train.csv')
hdr_v, val = load('val.csv')
hdr_s, test = load('test.csv')
print("headers:", hdr_t, "|", hdr_v, "|", hdr_s)
total = len(train) + len(val) + len(test)
print("total rows:", total, "| train", len(train), "| val", len(val), "| test", len(test))

allr = train + val + test
ids = [(r[4], r[5]) for r in allr]
print("unique osm ids in final table:", len(set(ids)), "of", len(ids))

def id_set(rows): return set((r[4], r[5]) for r in rows)
st, sv, ss = id_set(train), id_set(val), id_set(test)
print("split overlaps (train-val, train-test, val-test):", len(st & sv), len(st & ss), len(sv & ss))

labels = collections.Counter(r[1] for r in allr)
print("classes:", len(labels), "| min class:", min(labels.values()), "| max:", max(labels.values()))
print("empty names:", sum(1 for r in allr if not r[0].strip()))
print("top 4:", labels.most_common(4))
for nm, rs in (('val', val), ('test', test)):
    missing = set(labels) - set(r[1] for r in rs)
    print(f"classes missing from {nm}:", len(missing))

def norm(s): return re.sub(r"\s+", " ", s.strip().lower())
grid = collections.defaultdict(list)
for i, r in enumerate(allr):
    nm = norm(r[0])
    la = float(r[6]); lo = float(r[7])
    grid[(nm, r[2], r[3], math.floor(la/0.002), math.floor(lo/0.002))].append((la, lo))

def dist(a, b):
    dla = (a[0]-b[0])*111320
    dlo = (a[1]-b[1])*111320*math.cos(math.radians((a[0]+b[0])/2))
    return math.hypot(dla, dlo)

dups = 0
for (nm, k, v, cx, cy), items in grid.items():
    for i in range(len(items)):
        for j in range(i+1, len(items)):
            if dist(items[i], items[j]) <= 75.0: dups += 1
    for dx, dy in ((1,0),(0,1),(1,1),(-1,1)):
        nb = grid.get((nm, k, v, cx+dx, cy+dy))
        if not nb: continue
        for a in items:
            for b in nb:
                if dist(a, b) <= 75.0: dups += 1
print("remaining duplicate pairs <=75m:", dups)

print("first 3 train rows:")
for r in train[:3]: print(" ", r)
smallest = labels.most_common()[-1][0]
print("smallest class:", smallest)
for r in allr:
    if r[1] == smallest: print(" ", r); break
