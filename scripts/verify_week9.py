#!/usr/bin/env python3
"""Independent complete record comparison: frozen CSVs versus persisted Parquet."""
import argparse,csv,json
from pathlib import Path
from collections import Counter
from pyspark.sql import SparkSession

def signature(r,split):
    return (r['name'],r['label'],r['key'],r['value'],f"{float(r['lat']):.7f}",f"{float(r['lon']):.7f}",split)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-id',required=True); p.add_argument('--log-dir',required=True); a=p.parse_args()
    root=Path(__file__).resolve().parent.parent; reference={}; counts=Counter()
    for split in ('train','val','test'):
        with (root/'training'/f'{split}.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                key=(r['osm_type'],int(r['osm_id']))
                if key in reference: raise ValueError('duplicate reference entity')
                reference[key]=signature(r,split); counts[(r['label'],split)]+=1
    spark=SparkSession.builder.appName('week9-independent-verification').getOrCreate(); spark.sparkContext.setLogLevel('WARN')
    checked=0; mismatches=[]; actual=Counter()
    try:
        df=spark.read.parquet(f'hdfs://localhost:9000/data/curated/poi_clean/{a.run_id}')
        for row in df.toLocalIterator():
            r=row.asDict(); key=(r['osm_type'],r['osm_id']); ref=reference.pop(key,None)
            if not r['name'].strip() or ref!=signature(r,r['split']):
                if len(mismatches)<20: mismatches.append(str(key))
            checked+=1; actual[(r['label'],r['split'])]+=1
        passed=not mismatches and not reference and counts==actual and checked==309652
        result={'passed':passed,'checked':checked,'missing':len(reference),'mismatch_examples':mismatches,'per_class_split_counts_match':counts==actual}
        Path(a.log_dir,'verification.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
        if not passed: raise SystemExit(1)
    finally: spark.stop()
if __name__=='__main__': main()
