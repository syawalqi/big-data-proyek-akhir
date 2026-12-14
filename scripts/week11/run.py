#!/usr/bin/env python3
"""Week-11 capped training. Never reads test labels or runs historical scripts."""
import argparse,csv,fcntl,hashlib,json,os,signal,sys,threading,time,warnings,re,random
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[2]
EXPECTED={'train':'4eafe36375df60654bc14128b805e44de882dc45174074047978160683904a6a','val':'3b4faae7bf22114da9db725cf7efbd1371894c0f5e18ed4d8c81601d32977fa3','test':'5811c12809f4ec204deec0a2060d2d0bd94f5ded39016e119eb0c4f0043df7f9'}
CONFIG={'features':20000,'ngrams':[1,2],'min_df':2,'solver':'saga','C':1.0,'tol':.001,'max_iter':1000,'seed':42,'class_weight':'balanced'}
def hashfile(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def available():return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
def load(path):
 with path.open(newline='',encoding='utf-8') as f:
  reader=csv.DictReader(f)
  if reader.fieldnames!=['name','label','key','value','osm_type','osm_id','lat','lon']:raise ValueError('unexpected schema')
  rows=list(reader)
 seen=set()
 for r in rows:
  key=(r['osm_type'],int(r['osm_id']))
  if set(r)!=set(reader.fieldnames) or any(v is None for v in r.values()) or key in seen or not r['name'].strip() or r['label']!=r['key']+'='+r['value']:raise ValueError('invalid/duplicate row')
  seen.add(key)
 return rows
TOKEN=re.compile(r'(?u)\b\w\w+\b')
def tokens(s):return set(TOKEN.findall(s.lower()))
def norm(s):return ' '.join(s.lower().split())
def rules(rows):
 counts=defaultdict(Counter); names=defaultdict(set); labels=Counter()
 for r in rows:
  labels[r['label']]+=1;names[norm(r['name'])].add(r['label'])
  for t in tokens(r['name']):counts[t][r['label']]+=1
 cue={};weak=set()
 for t,c in counts.items():
  label,n=sorted(c.items(),key=lambda x:(-x[1],x[0]))[0];support=sum(c.values());purity=n/support
  if support>=20 and purity>=.8:cue[t]=(label,purity,support)
  elif support>=20 and len(c)>1:weak.add(t)
 return counts,names,cue,weak,sorted(labels,key=lambda x:(-labels[x],x))[0]
def rule_predict(name,cue,majority):
 matches=[(t,cue[t]) for t in tokens(name) if t in cue]
 if not matches:return majority,False
 _,v=min(matches,key=lambda x:(-x[1][1],-x[1][2],x[0]));return v[0],True

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
 if not re.fullmatch(r'[\w-]+',a.run_id):raise ValueError('invalid run ID')
 out=ROOT/'runs/week11'/a.run_id;modeldir=ROOT/'models/week11'/a.run_id
 if out.exists() and not a.resume:raise ValueError('run exists; use --resume after reviewing state')
 out.mkdir(parents=True,exist_ok=True);modeldir.mkdir(parents=True,exist_ok=True)
 cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
 if (cg/'memory.max').read_text().strip()!=str(3*1024**3) or (cg/'cpu.max').read_text().strip()!='100000 100000':raise RuntimeError('required cgroup CPU/RAM caps missing')
 statepath=out/'state.json';state=json.loads(statepath.read_text()) if statepath.exists() else {'config':CONFIG,'checkpoints':{},'status':'starting'}
 if state['config']!=CONFIG:raise ValueError('resume config mismatch')
 def save():statepath.write_text(json.dumps(state,indent=2))
 def record(k,detail):
  state['checkpoints'][k]={'result':'passed','detail':detail,'time':time.time()};save();print(k,detail,flush=True)
 stopped=threading.Event();cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
 if (cg/'cpu.max').read_text().strip()!='100000 100000' or (cg/'memory.max').read_text().strip()!=str(3*1024**3) or (cg/'memory.swap.max').read_text().strip()!='0':raise RuntimeError('resource enforcement missing')
 def watch():
  low=hot=0
  with (out/'resources.jsonl').open('a') as f:
   while not stopped.wait(2):
    temps=[]
    for d in Path('/sys/class/hwmon').glob('hwmon*'):
     try:
      if (d/'name').read_text().strip() not in ('k10temp','coretemp'):continue
      for t in d.glob('temp*_input'):temps.append(int(t.read_text())/1000)
     except OSError:pass
    ram=available();temp=max(temps,default=0);low=low+1 if ram<1024**3 else 0;hot=hot+1 if temp>=85 else 0
    f.write(json.dumps({'time':time.time(),'available_bytes':ram,'task_bytes':int((cg/'memory.current').read_text()),'temperature_c':temp,'cpu':(cg/'cpu.stat').read_text()})+'\n');f.flush()
    if low>=3 or hot>=3:
     state['safety_stop']='memory pressure' if low>=3 else 'temperature';save();os.kill(os.getpid(),signal.SIGTERM);return
 def interrupt(*_):raise KeyboardInterrupt('worker stopped')
 signal.signal(signal.SIGTERM,interrupt);thread=threading.Thread(target=watch,daemon=True);thread.start()
 began=time.time();lock=(ROOT/'runs/week11/worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  state['status']='waiting_for_memory';save();last=0
  while available()<4*1024**3:
   if time.time()-last>60:print('Waiting for 4 GiB available; currently %.2f GiB'%(available()/1024**3),flush=True);last=time.time()
   time.sleep(5)
  import numpy as np,scipy,sklearn,joblib,threadpoolctl
  from sklearn.feature_extraction.text import TfidfVectorizer
  from sklearn.linear_model import LogisticRegression
  from sklearn.pipeline import make_pipeline
  from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
  from sklearn.exceptions import ConvergenceWarning
  from importlib.metadata import version
  env={x:version(x) for x in ('numpy','scipy','scikit-learn','matplotlib','joblib','threadpoolctl')};env['python']=sys.version;env['threads']=threadpoolctl.threadpool_info();(out/'environment.json').write_text(json.dumps(env,indent=2))
  hashes={s:hashfile(ROOT/'training'/f'{s}.csv') for s in EXPECTED}
  if hashes!=EXPECTED:raise ValueError('frozen hash mismatch')
  source=hashfile(Path(__file__))
  if 'source_sha256' in state and state['source_sha256']!=source:raise ValueError('resume source mismatch')
  state.update(source_sha256=source,input_hashes=hashes,command=sys.argv,status='running');save()
  (out/'source.py').write_bytes(Path(__file__).read_bytes())
  train=load(ROOT/'training/train.csv');val=load(ROOT/'training/val.csv');classes=sorted({r['label'] for r in train})
  assert len(train)==247710 and len(val)==30971 and len(classes)==123 and sorted({r['label'] for r in val})==classes
  assert not ({(r['osm_type'],r['osm_id']) for r in train}&{(r['osm_type'],r['osm_id']) for r in val})
  record('W11-01','runtime, input hashes/counts, composite keys and cgroup limits verified')
  # Real comma-bearing records must retain their labels; independent parser regression fixture.
  fixture='name,label,key,value,osm_type,osm_id,lat,lon\n"A, ""B""\nC",shop=x,shop,x,node,1,0,0\n'
  import io
  assert list(csv.DictReader(io.StringIO(fixture)))[0]['name']=='A, "B"\nC'
  counts,names,cue,weak,majority=rules(train)
  assert rule_predict('unseenzzzz',cue,majority)==(majority,False)
  assert rule_predict('a b',{'a':('x',.9,20),'bb':('y',1,30)},majority)[0]==majority # tokenizer excludes single characters
  labels=[r['label'] for r in val];texts=[r['name'] for r in val]
  rulepairs=[rule_predict(x,cue,majority) for x in texts];rulepred=[x[0] for x in rulepairs]
  (out/'rules.json').write_text(json.dumps({'cues':cue,'majority_fallback':majority,'coverage':sum(x[1] for x in rulepairs)/len(val)},indent=2))
  record('W11-02','quoted CSV fixture, rule fallback/tokenization, name-only feature boundary; rules derived from train')
  def pipeline(iterations):return make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True,dtype=np.float32),LogisticRegression(solver='saga',l1_ratio=0.,C=1.,class_weight='balanced',random_state=42,tol=.001,max_iter=iterations,verbose=1))
  if 'W11-03' in state['checkpoints']:
   model=joblib.load(modeldir/'model.joblib')
  else:
   grouped=defaultdict(list)
   for r in train:grouped[r['label']].append(r)
   pilot=[]
   for label in classes:
    group=sorted(grouped[label],key=lambda r:(int(r['osm_id']),r['osm_type']));random.Random(42).shuffle(group);pilot.extend(group[:100])
   print('PILOT fit:',len(pilot),'rows; diagnostic only',flush=True)
   with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always');pilotmodel=pipeline(10);pilotmodel.fit([r['name'] for r in pilot],[r['label'] for r in pilot])
   (out/'pilot.json').write_text(json.dumps({'rows':len(pilot),'warnings':[str(x.message) for x in w]},indent=2));del pilotmodel,pilot,grouped
   print('FULL TRAINING starting; 247710 rows, names only',flush=True);fitstart=time.time()
   model=pipeline(1000)
   with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always');model.fit([r['name'] for r in train],[r['label'] for r in train])
   state['training_seconds']=time.time()-fitstart;state['training_warnings']=[str(x.message) for x in w];state['converged']=not any(issubclass(x.category,ConvergenceWarning) for x in w)
   assert list(model.classes_)==classes
   joblib.dump(model,modeldir/'model.joblib');model2=joblib.load(modeldir/'model.joblib')
   assert np.array_equal(model.predict(texts[:256]),model2.predict(texts[:256]));del model2
   (modeldir/'config.json').write_text(json.dumps({'config':CONFIG,'classes':classes,'hashes':hashes,'environment':env,'converged':state['converged'],'warnings':state['training_warnings']},indent=2))
   state['model_sha256']=hashfile(modeldir/'model.joblib');record('W11-03','full fit, saved model and reload match; converged='+str(state['converged']))
  if hashfile(modeldir/'model.joblib')!=state['model_sha256']:raise ValueError('artifact hash mismatch')
  prediction=[];confidence=[]
  for i in range(0,len(texts),256):
   prob=model.predict_proba(texts[i:i+256]);idx=prob.argmax(axis=1);prediction.extend(model.classes_[idx]);confidence.extend(prob.max(axis=1).tolist())
  def scores(gold,pred):return {'accuracy':float(accuracy_score(gold,pred)),'macro_f1':float(f1_score(gold,pred,labels=classes,average='macro',zero_division=0)),'rows':len(gold)}
  report=classification_report(labels,prediction,labels=classes,output_dict=True,zero_division=0);matrix=confusion_matrix(labels,prediction,labels=classes)
  masks=defaultdict(list);overlaps=Counter()
  for i,x in enumerate(texts):
   ts=tokens(x);flags={'descriptive':bool(ts&cue.keys()),'ambiguous':len(names.get(norm(x),()))>1,'generic':bool(ts) and ts<=weak,'oov':not bool(ts&counts.keys())}
   active=[k for k,v in flags.items() if v];overlaps[len(active)]+=1
   for k in active:masks[k].append(i)
  metrics={'model':scores(labels,prediction),'rules':scores(labels,rulepred),'rule_coverage':sum(x[1] for x in rulepairs)/len(val),'converged':state['converged'],'warnings':state['training_warnings'],'bands':{},'overlap_counts':dict(overlaps),'per_class':{c:report[c] for c in classes},'worst10':sorted(classes,key=lambda c:(report[c]['f1-score'],c))[:10]}
  for band in ('descriptive','ambiguous','generic','oov'):
   ix=masks[band];metrics['bands'][band]={'model':scores([labels[i] for i in ix],[prediction[i] for i in ix]),'rules':scores([labels[i] for i in ix],[rulepred[i] for i in ix])} if ix else {'rows':0}
  (out/'metrics.json').write_text(json.dumps(metrics,indent=2));np.save(out/'confusion.npy',matrix)
  with (out/'validation_predictions.csv').open('w',newline='') as f:
   wr=csv.writer(f);wr.writerow(['osm_type','osm_id','name','reference','prediction','confidence','rule_prediction'])
   for r,pred,conf,rp in zip(val,prediction,confidence,rulepred):wr.writerow([r['osm_type'],r['osm_id'],r['name'],r['label'],pred,conf,rp])
  # Recompute metrics from persisted predictions, not just in-memory output.
  with (out/'validation_predictions.csv').open(newline='') as f: saved=list(csv.DictReader(f))
  assert scores([r['reference'] for r in saved],[r['prediction'] for r in saved])==metrics['model']
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10});plots=ROOT/'deliverables/week11'/a.run_id;plots.mkdir(parents=True,exist_ok=True)
  def finish(name):
   plt.tight_layout();plt.savefig(plots/(name+'.png'),dpi=180);plt.savefig(plots/(name+'.pdf'));plt.close()
  x=np.arange(2);plt.figure(figsize=(6,4));plt.bar(x-.17,[metrics['rules']['accuracy'],metrics['rules']['macro_f1']],.34,color='.7',label='Keyword rules');plt.bar(x+.17,[metrics['model']['accuracy'],metrics['model']['macro_f1']],.34,color='.2',label='Logistic regression');plt.xticks(x,['Accuracy','Macro-F1']);plt.ylim(0,1);plt.title('Apakah model lebih baik daripada aturan kata?');plt.legend();finish('01-comparison')
  common=[c for c,n in Counter(r['label'] for r in train).most_common(12)];ids=[classes.index(c) for c in common];plt.figure(figsize=(10,8));plt.imshow(matrix[np.ix_(ids,ids)],cmap='Greys');plt.xticks(range(12),common,rotation=90);plt.yticks(range(12),common);plt.xlabel('Prediksi');plt.ylabel('Acuan');plt.title('Kategori mana yang tertukar? Submatriks 12 kategori terbesar');plt.colorbar();finish('02-confusion')
  bins=[]
  for k in range(10):
   ix=[i for i,c in enumerate(confidence) if k/10<=c and (c<(k+1)/10 or k==9)]
   if ix:bins.append((sum(confidence[i] for i in ix)/len(ix),sum(prediction[i]==labels[i] for i in ix)/len(ix),len(ix)))
  plt.figure(figsize=(6,4));plt.plot([0,1],[0,1],'--',color='.6');plt.plot([b[0] for b in bins],[b[1] for b in bins],'-o',color='black')
  for a1,b,n in bins:plt.annotate(str(n),(a1,b),fontsize=8)
  plt.xlabel('Rata-rata confidence');plt.ylabel('Proporsi benar');plt.title('Apakah confidence sesuai ketepatan? Angka = jumlah contoh');finish('03-reliability');(out/'confidence_bins.json').write_text(json.dumps(bins))
  assert {s:hashfile(ROOT/'training'/f'{s}.csv') for s in EXPECTED}==hashes
  record('W11-04','validation predictions independently rechecked; three chart types saved; test untouched')
  state.update(status='completed',elapsed_seconds=time.time()-began);save();print(json.dumps({k:metrics[k] for k in ('model','rules','converged')},indent=2),flush=True)
 except BaseException as e:
  state.update(status='failed',error=repr(e));save();raise
 finally:stopped.set();thread.join(5)
if __name__=='__main__':main()
