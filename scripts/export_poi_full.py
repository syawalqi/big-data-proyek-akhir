"""Export all POI-tagged nodes and ways from the Indonesia OSM extract.

POI keys: amenity, shop, tourism, leisure, office, craft, emergency, healthcare.
Ways: centroid of member node locations.
Output: data/poi_full.csv
"""
import csv
import osmium

POI_KEYS = ['amenity', 'shop', 'tourism', 'leisure', 'office', 'craft', 'emergency', 'healthcare']
SRC = "/home/galih/Projects/SEM 7/Big Data/data/indonesia-latest.osm.pbf"
OUT = "/home/galih/Projects/SEM 7/Big Data/data/poi_full.csv"
CACHE = "/home/galih/Projects/SEM 7/Big Data/data/node_locations.cache"


class POIExporter(osmium.SimpleHandler):
    def __init__(self, writer):
        super().__init__()
        self.writer = writer
        self.nodes = 0
        self.ways = 0
        self.skipped = 0

    def _tags_hit(self, obj):
        tags = {t.k: t.v for t in obj.tags}
        for k in POI_KEYS:
            if k in tags:
                return k, tags[k], tags.get('name', '')
        return None, None, None

    def _emit(self, typ, obj_id, hit, val, name, lat, lon):
        self.writer.writerow([typ, obj_id, name, hit, val, f"{lat:.7f}", f"{lon:.7f}"])

    def node(self, o):
        if not o.location.valid():
            return
        hit, val, name = self._tags_hit(o)
        if hit is None:
            return
        self._emit('node', o.id, hit, val, name, o.location.lat, o.location.lon)
        self.nodes += 1

    def way(self, o):
        hit, val, name = self._tags_hit(o)
        if hit is None:
            return
        lat = lon = 0.0
        n = 0
        try:
            for nd in o.nodes:
                loc = nd.location
                if loc.valid():
                    lat += loc.lat
                    lon += loc.lon
                    n += 1
        except Exception:
            n = 0
        if n == 0:
            self.skipped += 1
            return
        self._emit('way', o.id, hit, val, name, lat / n, lon / n)
        self.ways += 1


with open(OUT, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['osm_type', 'osm_id', 'name', 'key', 'value', 'lat', 'lon'])
    exp = POIExporter(w)
    exp.apply_file(SRC, locations=True, idx=f"sparse_file_array,{CACHE}")
    print(f"NODES={exp.nodes} WAYS={exp.ways} SKIPPED_NO_GEOM={exp.skipped}")
