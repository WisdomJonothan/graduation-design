from pathlib import Path as P
import json,itertools,collections,statistics
root=P('/homeB/wujiaheng')
x=json.loads(P('/homeC/wujiaheng/masquant-repro/results/author-textvqa-bf16-full/samples.json').read_text())['textvqa_val']
docs={r['doc']['question_id']:r['doc'] for r in x}
scores={'bf':{r['doc']['question_id']:r['exact_match'] for r in x}}
for m,d in [('mas','masquant-author-loss-modal-full-20261204/attempts'),('split','masquant-splitq-all4-full-20261203')]:
 v={}
 for p in sorted((root/d).glob('textvqa-*.try001/results/per_question_scores.jsonl')):
  assert not (p.parent/'failures.jsonl').read_text().strip()
  for r in map(json.loads,p.read_text().splitlines()):
   q=r['question_id'];assert q not in v and x[r['original_doc_id']]['doc']['question_id']==q
   v[q]=r['score']
 assert v.keys()==docs.keys() and len(v)==5000
 scores[m]=v
def clean(s):return ' '.join(s.lower().split())
def ans(q):return set(map(clean,docs[q]['answers']))-{'','unknown','unanswerable','n/a','no answer'}
a=collections.defaultdict(list)
for q,d in docs.items():a[clean(d['question'])].append(q)
pairs=[];used=set()
for k in sorted(a):
 for i,j in itertools.combinations(sorted(a[k]),2):
  u,v=[docs[q]['flickr_300k_url'] for q in [i,j]]
  if u and v and u!=v and not {u,v}&used and ans(i) and ans(j) and ans(i).isdisjoint(ans(j)):
   pairs.append((i,j));used.update([u,v]);break
def full(s,i,j):return s[i]==s[j]==1
res={'pairs':len(pairs)}
for m,s in scores.items():
 res[m]=dict(score=100*statistics.mean(s.values()),both=sum(full(s,i,j) for i,j in pairs),min_score=100*statistics.mean(min(s[i],s[j]) for i,j in pairs))
def overlap(ids):
 m={k:{i for i in ids if scores[k][i]<1} for k in ['mas','split']}
 return dict(bf_full=len(ids),mas_loss=len(m['mas']),split_loss=len(m['split']),common=len(m['mas']&m['split']))
res['all']=overlap([i for i,v in scores['bf'].items() if v==1])
z=[(i,j) for i,j in pairs if full(scores['bf'],i,j)]
res['paired']=overlap([q for p in z for q in p])
res['pair_loss']=dict(collections.Counter(''.join(str(int(not full(scores[k],i,j))) for k in ['mas','split']) for i,j in z))
print(res)
P('universal21.json').write_text(json.dumps(dict(summary=res,pairs=[dict(ids=[i,j],question=docs[i]['question'],scores={k:[s[i],s[j]] for k,s in scores.items()}) for i,j in pairs]),indent=2))
