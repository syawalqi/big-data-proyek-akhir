import osmium
import csv

POI_KEYS = {'amenity','shop','tourism','leisure','office','craft','emergency','healthcare','aeroway','railway','highway'}
LIMIT = 500_000
OUT = "/home/galih/Projects/SEM 7/Big Data/data/poi_sample_500k.csv"

class H(osmium.SimpleHandler):
    def __init__(self, writer):
        super().__init__()
        self.writer = writer
        self.count = 0
        self.stop_now = False
    def node(self, o):
        if self.stop_now: return
        tags = {t.k: t.v for t in o.tags}
        hit = None
        for k in POI_KEYS:
            if k in tags:
                hit = k
                break
        if hit is None:
            return
        if not o.location.valid():
            return
        self.writer.writerow([
            o.id,
            tags.get('name',''),
            hit,
            tags.get(hit,''),
            f"{o.location.lat:.7f}",
            f"{o.location.lon:.7f}",
        ])
        self.count += 1
        if self.count >= LIMIT:
            self.stop_now = True
            raise RuntimeError("LIMIT_REACHED")

with open(OUT, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['osm_id','name','key','value','lat','lon'])
    h = H(w)
    try:
        h.apply_file("/home/galih/Projects/SEM 7/Big Data/data/indonesia-latest.osm.pbf", locations=True)
    except RuntimeError as e:
        if "LIMIT_REACHED" not in str(e):
            raise
    print(f"EXPORTED={h.count}")
