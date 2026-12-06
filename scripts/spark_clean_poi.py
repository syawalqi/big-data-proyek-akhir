#!/usr/bin/env python3
"""Reproduce frozen POI preparation from HDFS; no model fitting."""
import argparse, csv, json, math, random, re, time
from collections import defaultdict
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import *


def normalize(r):
    name=re.sub(r'\s+', ' ', r.name or '').strip()
    lat,lon=float(r.lat),float(r.lon)
    if not math.isfinite(lat) or not math.isfinite(lon): raise ValueError('nonfinite coordinate')
    return (name, r.key+'='+r.value, r.key,r.value,r.osm_type,int(r.osm_id),lat,lon)


def dedup(item):
    _, values=item
    rows=list(values)
    if len(rows)>100000: raise ValueError('name/category group exceeds 100000 records')
    parent=list(range(len(rows))); buckets=defaultdict(list)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,r in enumerate(rows):
        a,b=math.floor(r[6]/.002),math.floor(r[7]/.002)
        for da in (-1,0,1):
            for db in (-1,0,1):
                for j in buckets[(a+da,b+db)]:
                    s=rows[j]
                    distance=math.hypot((r[6]-s[6])*111320,(r[7]-s[7])*111320*math.cos(math.radians((r[6]+s[6])/2)))
                    if distance<=75: parent[find(i)]=find(j)
        buckets[(a,b)].append(i)
    groups=defaultdict(list)
    for i in range(len(rows)): groups[find(i)].append(i)
    for members in groups.values():
        winner=min(members,key=lambda i:(rows[i][4]!='node',rows[i][5]))
        yield rows[winner]


def split_group(item):
    _,values=item; rows=sorted(values,key=lambda r:(r[5],r[4]))
    if len(rows)<200: return
    random.Random(42).shuffle(rows); n=max(1,round(.1*len(rows)))
    for i,r in enumerate(rows): yield tuple(r)+('test' if i<n else 'val' if i<2*n else 'train',)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-id',required=True); p.add_argument('--log-dir',required=True); a=p.parse_args()
    started=time.monotonic(); spark=SparkSession.builder.appName('week9-poi-preprocessing').getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    schema=StructType([StructField(n,StringType(),True) for n in ['osm_type','osm_id','name','key','value','lat','lon']])
    try:
        source=spark.read.schema(schema).option('header',True).option('multiLine',True).option('escape','"').option('mode','FAILFAST').csv('hdfs://localhost:9000/data/staging/poi_full.csv')
        raw=source.rdd.map(normalize).cache(); total=raw.count()
        named=raw.filter(lambda r:bool(r[0])).cache(); named_count=named.count(); raw.unpersist()
        clean=named.map(lambda r:((r[0].lower(),r[2],r[3]),r)).groupByKey(16).flatMap(dedup).cache()
        survivor_count=clean.count(); named.unpersist()
        output=clean.map(lambda r:(r[1],r)).groupByKey(16).flatMap(split_group)
        output_schema=StructType([StructField(n,t,False) for n,t in [('name',StringType()),('label',StringType()),('key',StringType()),('value',StringType()),('osm_type',StringType()),('osm_id',LongType()),('lat',DoubleType()),('lon',DoubleType()),('split',StringType())]])
        df=spark.createDataFrame(output,output_schema)
        uri=f'hdfs://localhost:9000/data/curated/poi_clean/{a.run_id}'
        df.write.mode('errorifexists').partitionBy('split').parquet(uri); clean.unpersist()
        written=spark.read.parquet(uri)
        counts={r['split']:r['count'] for r in written.groupBy('split').count().collect()}
        class_counts={r['label']:r['count'] for r in written.groupBy('label').count().collect()}
        report={'input':total,'named':named_count,'deduplicated':survivor_count,'final':sum(counts.values()),'classes':len(class_counts),'splits':counts,'spark':spark.version,'elapsed_seconds':time.monotonic()-started,'output':uri,'class_counts':class_counts}
        Path(a.log_dir,'preprocessing_summary.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)
        expected=(468994,339290,325582,309652,123)
        if tuple(report[k] for k in ['input','named','deduplicated','final','classes'])!=expected: raise ValueError('stage counts differ')
    finally: spark.stop()

if __name__=='__main__': main()
