#!/usr/bin/env python3
"""Bounded, logged week-9 execution. Run inside the documented user cgroup."""
import socket
import csv,hashlib,json,os,signal,subprocess as sp,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
RUN_ID=os.environ['WEEK9_RUN_ID']
if not RUN_ID or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in RUN_ID): raise ValueError('invalid run ID')
LOG=ROOT/'scripts/week9_logs'/RUN_ID; LOG.mkdir(exist_ok=True,parents=True)
ENV=os.environ.copy(); ENV.update(JAVA_HOME='/home/galih/.local/share/mise/installs/java/11.0.32+9',HADOOP_HOME='/home/galih/opt/hadoop-3.4.1',HADOOP_HEAPSIZE_MAX='512',HDFS_NAMENODE_OPTS='-Xmx512m -Xms256m',HDFS_DATANODE_OPTS='-Xmx512m -Xms256m',HADOOP_PID_DIR=str(Path('/home/galih/.cache/bigdata-week9-data/scripts/week9_logs')/RUN_ID/'pids'),HADOOP_LOG_DIR=str(Path('/home/galih/.cache/bigdata-week9-data/scripts/week9_logs')/RUN_ID/'hadoop'),PYSPARK_PYTHON='/home/galih/.cache/bigdata-week9-data/.venv-spark/bin/python',PYSPARK_DRIVER_PYTHON='/home/galih/.cache/bigdata-week9-data/.venv-spark/bin/python')
ENV['SPARK_HOME']='/home/galih/.cache/bigdata-week9-data/.venv-spark/lib/python3.11/site-packages/pyspark'
ENV['PATH']=ENV['JAVA_HOME']+'/bin:'+ENV['HADOOP_HOME']+'/bin:'+ENV['PATH']
for d in ('pids','hadoop','screenshots'): (LOG/d).mkdir(exist_ok=True)
HDFS=ENV['HADOOP_HOME']+'/bin/hdfs'; HADOOP=ENV['HADOOP_HOME']+'/bin/hadoop'
stop=threading.Event(); started=[]; shot=len(list((LOG/'screenshots').glob('*.png')))
console=(LOG/'console.log').open('a',buffering=1)

def say(s):
 print(s,flush=True); console.write(s+'\n')

def run(args,timeout=600,check=True,cwd=ROOT):
 say('$ '+sp.list2cmdline([str(x) for x in args]))
 p=sp.Popen([str(x) for x in args],cwd=cwd,env=ENV,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,start_new_session=True)
 def pump():
  for line in p.stdout: say(line.rstrip())
 t=threading.Thread(target=pump); t.start()
 try: rc=p.wait(timeout)
 except BaseException:
  if p.poll() is None:
   os.killpg(p.pid,signal.SIGTERM)
   try: p.wait(20)
   except sp.TimeoutExpired:
    os.killpg(p.pid,signal.SIGKILL); p.wait()
  raise
 finally: t.join()
 say('EXIT '+str(rc))
 if check and rc: raise RuntimeError('command failed: '+str(args))
 return rc

def capture(label,explanation):
 global shot
 shot+=1; name=f'{shot:02d}-{label}.png'
 say('\nEVIDENCE: '+label+'\n'+explanation)
 with (LOG/'notes.md').open('a') as f: f.write(f'\n## {shot}. {label}\n\n{explanation}\n\nCommand/output details: console.log.\n\n![{label}](screenshots/{name})\n')
 time.sleep(.6)
 clients=json.loads(sp.check_output(['hyprctl','clients','-j']))
 wins=[c for c in clients if c.get('class')=='week9-evidence']
 if not wins: raise RuntimeError('evidence terminal is unavailable')
 c=wins[0]; x,y=c['at']; w,h=c['size']
 sp.run(['grim','-g',f'{x},{y} {w}x{h}',str(LOG/'screenshots'/name)],check=True)

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def monitor():
 group=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
 low=0; hot=0
 with (LOG/'resources.jsonl').open('a') as f:
  while not stop.wait(2):
   mem=dict((a.rstrip(':'),int(b.split()[0])) for a,b in (line.split(None,1) for line in Path('/proc/meminfo').read_text().splitlines()))
   temps=[]
   for sensor in Path('/sys/class/hwmon').glob('hwmon*/temp*_input'):
    try: temps.append(int(sensor.read_text())/1000)
    except (ValueError,OSError): pass
   hottest=max(temps,default=0); hot=hot+1 if hottest>=85 else 0
   f.write(json.dumps({'temperature_c':hottest,'time':time.time(),'task_bytes':int((group/'memory.current').read_text()),'host_available_kib':mem['MemAvailable'],'cpu_stat':(group/'cpu.stat').read_text()})+'\n'); f.flush()
   low=low+1 if mem['MemAvailable']<1048576 else 0
   if low>=3 or hot>=3: os.kill(os.getpid(),signal.SIGTERM); return

def main():
 available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
 if available<4*1024*1024: raise RuntimeError('less than 4 GiB available RAM')
 cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
 if (cg/'memory.max').read_text().strip()!=str(3*1024**3): raise RuntimeError('aggregate memory cap missing')
 if (cg/'cpu.max').read_text().strip()!='100000 100000': raise RuntimeError('CPU cap missing or incorrect')
 say('CGROUP '+str(cg)+' memory.max='+ (cg/'memory.max').read_text().strip()+' cpu.max='+ (cg/'cpu.max').read_text().strip())
 files=[ROOT/'indonesia-latest.osm.pbf',ROOT/'poi_full.csv',ROOT/'training/cleaning_report.txt']+[ROOT/'training'/f'{s}.csv' for s in ('train','val','test')]
 manifest={str(p.relative_to(ROOT)):{'sha256':digest(p),'bytes':p.stat().st_size} for p in files}
 with (ROOT/'poi_full.csv').open(newline='') as f:
  if next(csv.reader(f))!=['osm_type','osm_id','name','key','value','lat','lon']: raise ValueError('unexpected input header')
 (LOG/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
 run([ENV['JAVA_HOME']+'/bin/java','-version']); run([HADOOP,'version']); run([ENV['PYSPARK_PYTHON'],'--version']); run([ENV['PYSPARK_PYTHON'],'-m','pip','freeze'])
 run([ENV['JAVA_HOME']+'/bin/jps','-l'])
 existing=sp.check_output([ENV['JAVA_HOME']+'/bin/jps','-l'],env=ENV,text=True)
 if any(k in existing for k in ('NameNode','DataNode','SparkSubmit')): raise RuntimeError('pre-existing Java workload; ownership unresolved')
 capture('runtime','Java 11 and Python 3.11 are explicit. Hadoop stores files; Spark will process the extracted CSV. The raw PBF is not parsed again.')
 spark=Path('/home/galih/.cache/bigdata-week9-data/.venv-spark/bin/spark-submit')
 opts=['--master','local[1]','--driver-memory','1g','--conf','spark.sql.shuffle.partitions=16','--conf','spark.driver.maxResultSize=128m']
 run([spark,*opts,ROOT/'scripts/test_week9.py'])
 capture('smoke-tests','Python worker serialization, typed Parquet read/write, and cleaning edge cases passed before the full dataset was used.')
 for role in ('namenode','datanode'):
  started.append(role); run([HDFS,'--daemon','start',role])
 deadline=time.monotonic()+180
 for port in (9000,9870,9864):
  while True:
   try:
    with socket.create_connection(('localhost',port),timeout=2): pass
    break
   except OSError:
    if time.monotonic()>deadline: raise RuntimeError('HDFS readiness timeout on port '+str(port))
    time.sleep(2)
 run([HDFS,'dfsadmin','-safemode','wait'],timeout=120); run([HDFS,'dfsadmin','-report'])
 run(['curl','-sf','-o','/dev/null','http://localhost:9870/']); run(['curl','-sf','-o','/dev/null','http://localhost:9864/'])
 capture('hdfs-ready','NameNode manages metadata and DataNode holds blocks. Safe mode has ended. No YARN service is started because Spark runs locally.')
 run([HADOOP,'fs','-mkdir','-p','/data/raw/osm','/data/staging','/data/curated','/data/evidence/'+RUN_ID])
 for name,target in [('indonesia-latest.osm.pbf','/data/raw/osm/indonesia-latest.osm.pbf'),('poi_full.csv','/data/staging/poi_full.csv')]:
  if run([HADOOP,'fs','-test','-e',target],check=False)!=0: run([HADOOP,'fs','-put','-p',name,target])
  p=sp.Popen([HADOOP,'fs','-cat',target],env=ENV,stdout=sp.PIPE,stderr=(LOG/'hash-stderr.log').open('a'))
  h=hashlib.sha256(); size=0
  for b in iter(lambda:p.stdout.read(1024*1024),b''): h.update(b); size+=len(b)
  if p.wait()!=0 or h.hexdigest()!=manifest[name]['sha256'] or size!=manifest[name]['bytes']: raise ValueError('HDFS content mismatch')
  say(f'CONTENT VERIFIED {target} bytes={size} sha256={h.hexdigest()}'); run([HDFS,'fsck',target,'-files','-blocks'])
  capture('stored-'+name.split('.')[0],'The uploaded file has exactly the same bytes as the local source. fsck checks HDFS block health; this is storage evidence, not model evaluation.')
 run([spark,*opts,ROOT/'scripts/spark_clean_poi.py','--run-id',RUN_ID,'--log-dir',LOG],timeout=1800)
 report=json.loads((LOG/'preprocessing_summary.json').read_text())
 for key in ('input','named','deduplicated','final','splits'):
  say('RECORDED SPARK RESULT: '+key+' = '+str(report[key]))
  capture('preprocessing-'+key,{'input':'468,994 extracted POIs are the input table, not the count of all OSM elements. The raw PBF also contains roads and other objects.','named':'Whitespace is normalized and empty names removed because the experiment requires a name as input. This excludes 129,704 records; it does not repair missing names.','deduplicated':'Same-name/category records connected within 75 metres form components. Prefer a node, then the lowest ID. Chaining can connect endpoints farther apart, so this is a heuristic rather than proven identity.','final':'Only categories with at least 200 surviving records remain: 309,652 records and 123 categories. This reduces very rare labels and limits the study to supported categories.','splits':'Per-category ID sorting and a fresh Python seed-42 shuffle reproduce frozen train/validation/test membership. Entity separation does not guarantee unseen names. Training learns only from train; validation tunes; test is reserved for final performance.'}[key]+' This screenshot displays the recorded Spark summary, not a live stage animation.')
 run([spark,*opts,ROOT/'scripts/verify_week9.py','--run-id',RUN_ID,'--log-dir',LOG],timeout=1200)
 capture('full-verification','All persisted Parquet records were checked against the frozen CSVs, including split assignment and cleaned fields. No model predictions or test performance were evaluated.')
 for p in files:
  if digest(p)!=manifest[str(p.relative_to(ROOT))]['sha256']: raise ValueError('local input changed')
 for name in ('input_manifest.json','preprocessing_summary.json','verification.json'):
  run([HADOOP,'fs','-put',name,'/data/evidence/'+RUN_ID+'/'+name],cwd=LOG)
 (LOG/'SUCCESS').write_text('Full storage, preprocessing and verification passed.\n')

if __name__=='__main__':
 def interrupted(*_): raise KeyboardInterrupt('resource stop or interruption')
 signal.signal(signal.SIGTERM,interrupted)
 thread=threading.Thread(target=monitor,daemon=True); thread.start(); status='FAILED'; began=time.monotonic()
 try:
  main(); status='PASSED'
 except BaseException:
  import traceback; say(traceback.format_exc())
 finally:
  for role in reversed(started): run([HDFS,'--daemon','stop',role],check=False)
  run([ENV['JAVA_HOME']+'/bin/jps','-l'],check=False)
  run(['free','-m'],check=False)
  say('FINAL STATUS '+status+'; elapsed seconds '+str(round(time.monotonic()-began,2)))
  try: capture('shutdown','Task-started HDFS services have been stopped; persisted files remain. Review the process listing and measured memory rather than assuming exact RAM recovery.')
  except Exception as e: say('Capture failed: '+str(e))
  stop.set(); thread.join(5)
  (LOG/'status.json').write_text(json.dumps({'status':status,'elapsed_seconds':time.monotonic()-began},indent=2))
 if status!='PASSED': raise SystemExit(1)
