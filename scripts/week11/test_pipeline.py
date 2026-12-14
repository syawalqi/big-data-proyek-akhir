import csv,tempfile,unittest
from pathlib import Path
import run
class PipelineTests(unittest.TestCase):
 def test_csv(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'data.csv'
   with p.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['name','label','key','value','osm_type','osm_id','lat','lon']);w.writerow(['A, "B"\nC','shop=x','shop','x','node',1,0,0])
   self.assertEqual(run.load(p)[0]['name'],'A, "B"\nC')
   with p.open('a',newline='') as f:csv.writer(f).writerow(['dup','shop=x','shop','x','node',1,0,0])
   with self.assertRaises(ValueError):run.load(p)
 def test_rules(self):
  data=[{'name':'Klinik '+str(i),'label':'health=x'} for i in range(20)]+[{'name':'Toko '+str(i),'label':'shop=x'} for i in range(20)]
  _,names,cues,weak,majority=run.rules(data)
  self.assertEqual(run.rule_predict('Klinik Baru',cues,majority),('health=x',True))
  self.assertEqual(run.rule_predict('unseenxyz',cues,majority),(majority,False))
  self.assertEqual(run.norm(' A\t B '),'a b')
 def test_train_only_vocabulary(self):
  from sklearn.feature_extraction.text import TfidfVectorizer
  v=TfidfVectorizer();v.fit(['klinik sehat','toko sehat']);v.transform(['unseenxyz'])
  self.assertNotIn('unseenxyz',v.vocabulary_)
if __name__=='__main__':unittest.main()
