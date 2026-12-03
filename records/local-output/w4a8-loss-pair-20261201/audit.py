import json
from pathlib import Path
from statistics import mean, stdev
from math import sqrt
r=Path.home()/'masquant-repro/results'
out={}
for name,control,experiment,n in [('OCRBench','author-w4a8-continuation-full','author-w4a8-eq1-20261201-full',1000),('TextVQA','author-textvqa-w4a8-full','author-textvqa-eq1-w4a8-full',5000)]:
    groups=[]
    for path in [r/control,r/experiment]:
        data=next(iter(json.loads((path/'samples.json').read_text()).values()))
        docs={d['doc_id']:d for d in data}
        assert len(data)==len(docs)==n and set(docs)==set(range(n))
        failures=(path/'failures.jsonl').read_text().splitlines()
        groups.append((docs,len(failures)))
    rows=[]
    for i in range(n):
        a,b=(g[0][i] for g in groups)
        assert a['doc']==b['doc'] and a['target']==b['target']
        def score(d):
            return float(d['exact_match'] if name=='TextVQA' else d['ocrbench_accuracy']['score'])
        rows.append((score(a),score(b)))
    changes=[b-a for a,b in rows]
    out[name]=dict(n=n,control=100*mean(a for a,b in rows),equal=100*mean(b for a,b in rows),delta=100*mean(changes),paired_se=100*stdev(changes)/sqrt(n),better=sum(d>0 for d in changes),worse=sum(d<0 for d in changes),failures=[g[1] for g in groups])
dest=Path(__file__).parent/'paired.json'
dest.write_text(json.dumps(out,indent=2))
print(dest.read_text())
