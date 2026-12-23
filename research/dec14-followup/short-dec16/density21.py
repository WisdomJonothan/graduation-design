from cpu21 import *
sub=set(read(P('hold-inputs/draw1-seed3-author/plan.json'))['question_ids'])
assert len(sub)==714 and sub<=docs.keys()
res={}
for tag,qs in [('all',set(docs)),('714',sub),('286',docs.keys()-sub)]:
 res[tag]={}
 for i in range(3):
  ids=sorted(q for q in qs if min(2,len(docs[q]['ocr_tokens'])//10)==i)
  x=slices(ids)
  res[tag][i]=x
  print(tag,i,len(ids),round(x['before'],3),round(x['after'],3),round(x['gain'],3),x['wins'])
 vals=[(data[g][q][3],data[g][q][3 if len(docs[q]['ocr_tokens'])>=20 else 1]) for g in groups for q in qs]
 res[tag]['dense_only']=audit(vals,100)
 print('only dense',res[tag]['dense_only'])
P('density21.json').write_text(json.dumps(res,indent=2))
cases=[]
for g in groups:
 def pred(d):
  idx={r['doc_id']:r['question_id'] for r in rows(d/'per_question_scores.jsonl')}
  return {idx[r['doc_id']]:r['prediction'] for r in rows(d/'predictions.jsonl')}
 a=pred(P('only18-'+g+'-author'))
 b={}
 for k in ['rank6','hold17']:
  d=P(k+'-'+g+'-author')
  if (d/'predictions.jsonl').exists():b.update(pred(d))
 assert set(a)==set(b)==set(docs)
 for q in docs:
  v=data[g][q]
  if v[1]!=v[3]:cases.append([g,q,docs[q]['question'],a[q],b[q],v[1],v[3]])
with open('changed21.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['group','question_id','question','rank_answer','both_answer','rank_score','both_score'])
 for row in cases:w.writerow(["'"+x if isinstance(x,str) and x.startswith(('=','+','-','@')) else x for x in row])
print('changes',len(cases),sum(r[-1]>r[-2] for r in cases))
for q in [37268,35270]:print([r for r in cases if r[1]==q][:2])
