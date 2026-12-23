import csv,json,re
from collections import Counter
def norm(x):return ''.join(c for c in x.casefold() if c.isalnum())
t=Counter()
with open('changed21.csv',encoding='utf-8-sig') as f:
 for g,q,quest,x,y,a,b in list(csv.reader(f))[1:]:
  k='same_letters_digits' if norm(x)==norm(y) else 'contained' if norm(x) and norm(y) and (norm(x) in norm(y) or norm(y) in norm(x)) else 'other'
  t[k+('_up' if float(b)>float(a) else '_down')]+=1
print(t)
open('surface21.json','w').write(json.dumps(t,indent=2))
