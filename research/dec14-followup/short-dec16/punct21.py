from density21 import *
def norm(x):return ''.join(c for c in x.casefold() if c.isalnum())
res={};pairs={}
for g in groups:
 a=pred(P('only18-'+g+'-author'));b={}
 for k in ['rank6','hold17']:
  d=P(k+'-'+g+'-author')
  if (d/'predictions.jsonl').exists():b.update(pred(d))
 pairs[g]={}
 for q in docs:
  _,r,_,c,_,_=data[g][q]
  switch=bool(norm(a[q])) and norm(a[q])==norm(b[q]) and a[q]!=b[q]
  pairs[g][q]=(c,r if switch else c,switch)
for name,ids in [('all',docs.keys()),('714',sub),('286',docs.keys()-sub)]:
 res[name]={}
 for g in list(groups)+['average']:
  vals=[pairs[h][q] for h in (groups if g=='average' else [g]) for q in ids]
  res[name][g]=dict(swaps=sum(z for x,y,z in vals),**audit([(x,y) for x,y,z in vals],100))
 print(name,res[name]['average'],[round(res[name][g]['gain'],3) for g in groups])
P('punct21.json').write_text(json.dumps(res,indent=2))
