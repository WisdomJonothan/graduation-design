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
def cross(prefix,g,n):
 task='ocrbench' if prefix=='ocr' else 'docvqa_val'
 v=[];dec=[];ref=None
 for a in ('base','rank','scale','both'):
  d=P(prefix+a+'-'+g+'-author')
  if not (d/'diagnostic-summary.json').exists():return None
  assert not (d/'failures.jsonl').read_text().strip()
  trace=indexed(rows(d/'input_tensor_trace.jsonl'),n)
  if ref is not None:assert ref==trace
  ref=trace
  samples=indexed(read(d/'samples.json')[task],n)
  vals=[float(samples[i]['ocrbench_accuracy']['score'] if prefix=='ocr' else samples[i]['anls']) for i in range(n)]
  assert abs(mean(vals)-read(d/'summary.json')['results'][task]['ocrbench_accuracy,none' if prefix=='ocr' else 'anls,none'])<1e-8
  v.append(vals)
  if a in ('rank','both'):
   toks=indexed(rows(d/'token_trace.jsonl'),n)
   acts=indexed(read(d/'decisions.json'),n)
   assert all(toks[i]['output_ids'][0]==(z['ids'][1] if z['swap'] else z['post_penalty_top']) for i,z in acts.items())
   dec.append([acts[i] for i in range(n)])
 return summarize(zip(*v,*dec),1000 if prefix=='ocr' else 100)
report={}
fresh=set(read(P('hold-inputs/draw1-seed3-author/plan.json'))['question_ids'])
for g,baseline in read(P('compare18.json'))['groups'].items():
 data=text(g)
 for task,qs in [('text1000',data.keys()),('text714',fresh)]:
  res=summarize([data[q] for q in qs],100)
  if task=='text1000':
   for k in ['base','rank','both','scale']:assert abs(res[k]-baseline['dynamic' if k=='scale' else k])<1e-6
  report.setdefault(task,{})[g]=res
for i in range(2880):
 for prefix,glist,n in [('doc',['draw1-seed3','draw2-seed4','draw1-seed4','draw2-seed3','draw1-seed2','draw2-seed2'],226),('ocr',['draw2-seed4','draw1-seed2','draw2-seed2'],1000)]:
  for g in glist:
   if g in report.setdefault(prefix,{}):continue
   res=cross(prefix,g,n)
   if res:report[prefix][g]=res
 avg={t:{k:mean(a[k] for a in groups.values()) for k in next(iter(groups.values()))} for t,groups in report.items() if groups}
 p=P('select21.tmp');p.write_text(json.dumps(dict(groups=report,avg=avg),indent=2));p.replace('select21.json')
 if not i:print(avg,report['doc'],flush=True)
 if '--watch' not in sys.argv or len(report['doc'])+len(report['ocr'])==9:break
 time.sleep(120)
