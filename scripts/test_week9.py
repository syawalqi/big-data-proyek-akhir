#!/usr/bin/env python3
"""Targeted transformation tests and Spark worker/Parquet smoke check."""
import csv,io,math,tempfile
from types import SimpleNamespace
from pathlib import Path
from spark_clean_poi import normalize,dedup,split_group
from pyspark.sql import SparkSession

def row(name='Test',oid=1,kind='node',lat=-7.0,lon=110.0):
 return normalize(SimpleNamespace(name=name,key='shop',value='florist',osm_type=kind,osm_id=str(oid),lat=str(lat),lon=str(lon)))
def main():
 assert row('  A\u00a0 B\t C ')[0]=='A B C'
 text='"A, ""B""\nC",x\n'; assert list(csv.reader(io.StringIO(text)))[0][0]=='A, "B"\nC'
 a=row(oid=10,kind='way'); b=row(oid=20); c=row(oid=5,lat=-7.0005)
 assert list(dedup(('x',[a,b,c])))==[c]
 chain=[row(oid=i+1,lat=-7+i*.0006) for i in range(3)]
 assert len(list(dedup(('x',chain))))==1
 assert len(list(dedup(('x',[row(oid=1),row(oid=2,lat=-7.001)]))))==2
 for distance,expected in [(74.99,1),(75.01,2)]:
  assert len(list(dedup(('x',[row(oid=1,lat=-.002001),row(oid=2,lat=-.002001+distance/111320)]))))==expected
 assert not list(split_group(('x',[row(oid=i) for i in range(199)])))
 out=list(split_group(('x',[row(oid=i) for i in range(205)])))
 assert [sum(r[-1]==s for r in out) for s in ('train','val','test')]==[165,20,20]
 assert out==list(split_group(('x',reversed([row(oid=i) for i in range(205)]))))
 spark=SparkSession.builder.appName('week9-smoke').getOrCreate(); spark.sparkContext.setLogLevel('WARN')
 try:
  assert spark.sparkContext.parallelize([1,2],2).map(lambda n:n+1).collect()==[2,3]
  with tempfile.TemporaryDirectory(prefix='week9-smoke-') as d:
   p=str(Path(d)/'parquet'); spark.createDataFrame([(1,'quoted, name')],['id','name']).write.parquet(p)
   assert spark.read.parquet(p).first()['name']=='quoted, name'
  print('PASS: normalization, CSV fixture, chain dedup, node preference, grid boundary, 75m distance, support threshold, deterministic splits, Python workers, Parquet',flush=True)
 finally: spark.stop()
if __name__=='__main__': main()
