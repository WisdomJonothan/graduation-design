from pathlib import Path as P
import json, time,sys
from statistics import mean
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
def indexed(seq,n):
 r={a['doc_id']:a for a in seq}
 assert len(seq)==len(r)==n and set(r)==set(range(n))
 return r
def summarize(records,f):
 def choices(b,r,s,c,m,t):
  u,v=m["margin"],t["margin"]
  def conf(z):return -z["adjusted"] if z["swap"] else z["adjusted"] if z["margin"]<=1 else z["margin"]
  def token(z):return z["ids"][1] if z["swap"] else z["post_penalty_top"]
  disagree=token(m)!=token(t)
  fallback=(u>v) and disagree
  return dict(select=r if fallback else c,base=b,rank=r,both=c,larger=c if v>u else r,adjusted=c if conf(t)>conf(m) else r,guard=r if u>v+1 else c,guard_rate=(u>v+1),scale=s)
 a=[choices(*x) for x in records]
 return {k:mean(x[k] for x in a)*(100 if k=='guard_rate' else f) for k in a[0]}
def text(g):
 out={}
 for label,pairs in [('rank',[('only18','only18')]),('both',[('hold17','hold'),('rank6','rank6')])]:
  data={}
  for folder,w in pairs:
   d=P(folder+'-'+g+'-author');b=P(w+'-inputs')/(g+'-author')/'out'
   if folder=="hold17" and not (d/"decisions.json").exists():continue
   dec=read(d/'decisions.json');n=len(dec);a=indexed(dec,n)
   x,y=[indexed(rows(t/'per_question_scores.jsonl'),n) for t in (b,d)]
   for j,r in a.items():
    q=x[j]['question_id'];assert q==y[j]['question_id'] and q not in data
    data[q]=(x[j]['score'],y[j]['score'],r)
  out[label]=data
 assert len(out['rank'])==1000 and out['rank'].keys()==out['both'].keys()
 return {q:(b,r,s,c,m,t) for q,(b,r,m) in out['rank'].items() for s,c,t in [out['both'][q]]}
from collections import Counter
import csv,math
groups=read(P('compare18.json'))['groups']
data={g:text(g) for g in groups}
docs={x['doc']['question_id']:x['doc'] for x in read(P('only18-draw1-seed3-author/samples.json'))['textvqa_val']}
assert len(docs)==1000 and all(x.keys()==docs.keys() for x in data.values())
def reduction(paths,n):
 c=[read(p/'coverage.json') for p in paths]
 assert all(len(x['counts'])==252 and len(set(x['counts']))==1 for x in c)
 assert sum(x['counts'][0] for x in c)==n
 return 100*(1-sum(x['errors'][1] for x in c)/sum(x['errors'][0] for x in c))
def audit(v,f):
 a,b=zip(*v)
 return dict(n=len(v),before=mean(a)*f,after=mean(b)*f,gain=mean(y-x for x,y in v)*f,up=sum(y>x for x,y in v),down=sum(y<x for x,y in v))
out={}
for task in ['text','doc']:
 records={}
 for g in groups:
  if task=='text':
   paths=[P(k+'-'+g+'-author') for k in ['hold17','rank6']]
   paths=[p for p in paths if (p/'coverage.json').exists()]
   v=[(r,c) for b,r,s,c,m,t in data[g].values()]
  else:
   paths=[P('docboth-'+g+'-author')]
   if not (paths[0]/'diagnostic-summary.json').exists():continue
   a,b=[indexed(read(P('doc'+k+'-'+g+'-author')/'samples.json')['docvqa_val'],226) for k in ['rank','both']]
   assert all(a[i]['doc']['questionId']==b[i]['doc']['questionId'] for i in a)
   v=[(a[i]['anls'],b[i]['anls']) for i in a]
  records[g]=dict(reduction=reduction(paths,len(v)),**audit(v,100))
 out[task]=records
 x=[a['reduction'] for a in records.values()];y=[a['gain'] for a in records.values()]
 def centered(z):return [i-mean(z) for i in z]
 x,y=centered(x),centered(y)
 out[task+'_corr']=sum(a*b for a,b in zip(x,y))/math.sqrt(sum(a*a for a in x)*sum(b*b for b in y))
 print(task,[(g,round(z['reduction'],2),round(z['gain'],2)) for g,z in records.items()],out[task+'_corr'])
def slices(qs):
 v=[(data[g][q][1],data[g][q][3]) for g in groups for q in qs]
 return dict(questions=len(qs),wins=sum(sum(data[g][q][3]-data[g][q][1] for q in qs)>1e-7 for g in groups),**audit(v,100))
out['buckets']={}
for k,fn in [('words',lambda d:min(3,len(Counter(d['answers']).most_common(1)[0][0].split()))),('ocr',lambda d:min(2,len(d['ocr_tokens'])//10)),('digits',lambda d:any(c.isdigit() for c in Counter(d['answers']).most_common(1)[0][0]))]:
 for val in sorted(set(map(fn,docs.values()))):
  z=slices([q for q,d in docs.items() if fn(d)==val])
  out['buckets'][k+str(val)]=z
  print(k,val,z['questions'],round(z['gain'],2),z['wins'])
changes={}
for q in docs:
 diffs=[data[g][q][3]-data[g][q][1] for g in groups]
 changes[q]=[sum(d>0 for d in diffs),sum(d<0 for d in diffs),mean(diffs)]
out['consistency']=dict(Counter('mixed' if a*b else 'only_up' if a else 'only_down' if b else 'same' for a,b,d in changes.values()))
print(out['consistency'])
with open('cpu21-cases.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['question_id','question','up','down','mean_delta'])
 for q in sorted(docs,key=lambda q:-abs(changes[q][2])):w.writerow([q,docs[q]['question'],*changes[q]])
out['ocr']={}
for g,p in [('draw1-seed3','retry'),('draw2-seed4','ocr')]:
 a,b=[indexed(read(P(p+k+'-'+g+'-author')/'samples.json')['ocrbench'],1000) for k in ['rank','both']]
 assert all(a[i]['doc']==b[i]['doc'] for i in a)
 out['ocr'][g]={}
 for k in sorted(set(x['doc']['question_type'] for x in a.values())):
  v=[(a[i]['ocrbench_accuracy']['score'],b[i]['ocrbench_accuracy']['score']) for i in a if a[i]['doc']['question_type']==k]
  out['ocr'][g][k]=audit(v,len(v))
 print(g,[(k,round(v['gain'])) for k,v in out['ocr'][g].items()])
P('cpu21.json').write_text(json.dumps(out,indent=2))
