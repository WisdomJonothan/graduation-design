import json, itertools,collections
from pathlib import Path as P
from statistics import mean
def read(p):return json.loads(P(p).read_text())
def rows(p):return list(map(json.loads,P(p).read_text().splitlines()))
def norm(s):return ' '.join(s.lower().split())
plan=read('../experiment-2-frozen1000.json')
img=dict(zip(plan['question_ids'],plan['image_ids']))
docs={x['doc']['question_id']:x['doc'] for x in read('only18-draw1-seed3-author/samples.json')['textvqa_val']}
groups=collections.defaultdict(list)
for q,d in docs.items():groups[norm(d['question'])].append(q)
def ans(q):return set(map(norm,docs[q]['answers']))-{'','unanswerable','unknown','no answer','n/a'}
pairs=[(a,b) for qs in groups.values() for a,b in itertools.combinations(sorted(qs),2) if img[a]!=img[b] and ans(a) and ans(b) and ans(a).isdisjoint(ans(b))]
def get(path):
 d={r['doc_id']:r for r in rows(path/'per_question_scores.jsonl')}
 return {d[r['doc_id']]['question_id']:(r['output_ids'],d[r['doc_id']]['score']) for r in rows(path/'token_trace.jsonl')}
out={}
for g in read('compare18.json')['groups']:
 paths=[P('only18-inputs')/(g+'-author')/'out',P('only18-'+g+'-author')]
 both={}
 for k in ['rank6','hold17']:
  p=P(k+'-'+g+'-author')
  if (p/'token_trace.jsonl').exists():both.update(get(p))
 out[g]={}
 for name,x in zip(['base','rank','both'],[get(p) for p in paths]+[both]):
  assert x.keys()==docs.keys()
  out[g][name]=dict(same=sum(x[a][0]==x[b][0] for a,b in pairs),both_full=sum(x[a][1]==x[b][1]==1 for a,b in pairs),weak=100*mean(min(x[a][1],x[b][1]) for a,b in pairs))
report=dict(pairs=pairs,questions=len(set(sum(pairs,()))),templates=len(set(norm(docs[a]['question']) for a,b in pairs)),results=out)
print(len(pairs),report['questions'],report['templates'],out)
P('pairpilot21.json').write_text(json.dumps(report,indent=2))
