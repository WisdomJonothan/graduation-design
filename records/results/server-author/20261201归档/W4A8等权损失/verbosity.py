from collections import Counter
from pathlib import Path
from statistics import mean,median
import json, pyarrow.parquet as pq
from lmms_eval.tasks.textvqa.utils import EvalAIAnswerProcessor
root=Path.home()/'masquant-repro'
w=Path(__file__).parent
docs=[d for f in sorted((root/'data/textvqa-val').glob('*.parquet')) for d in pq.read_table(f,columns=['question_id','answers']).to_pylist()]
proc=EvalAIAnswerProcessor()
def norm(s):
    return ' '.join(proc(s).split())
def scores(doc,p):
    pred=norm(p)
    labels=Counter(norm(a) for a in doc['answers'])
    exact=min(1,0.3*labels.get(pred,0))
    span=max((min(1,0.3*c) for a,c in labels.items() if a and (' '+a+' ') in (' '+pred+' ')),default=0)
    return exact,span,len(pred.split())
conditions=['author-textvqa-w4a8-full','author-textvqa-eq1-w4a8-full']
all_scores=[]
out={}
for c in conditions:
    f=root/'results'/c
    samples=next(iter(json.loads((f/'samples.json').read_text()).values()))
    assert len(samples)==len(docs)==5000 and {x['doc_id'] for x in samples}==set(range(len(docs)))
    samples.sort(key=lambda s:s['doc_id'])
    results=[]
    for s,d in zip(samples,docs):
        assert s['doc']['question_id']==d['question_id'] and len(d['answers'])==10
        metric=scores(d,s['filtered_resps'][0])
        assert abs(metric[0]-s['exact_match'])<1e-6
        results.append(metric)
    all_scores.append(results)
    out[c]={'official':100*mean(z[0] for z in results),'reference_substring_oracle':100*mean(z[1] for z in results),'mean_normalized_words':mean(z[2] for z in results),'median_normalized_words':median(z[2] for z in results),'word_count_gt30':sum(z[2]>30 for z in results)}
out['paired']={'gained_official_previously_contained_valid_span':sum(b[0]>a[0] and a[1]>=b[0] for a,b in zip(*all_scores)), 'gained_official_previously_no_valid_span':sum(b[0]>a[0] and a[1]==0 for a,b in zip(*all_scores)),'gained_official_previously_partial_span':sum(b[0]>a[0] and 0<a[1]<b[0] for a,b in zip(*all_scores))}
(w/'verbosity.json').write_text(json.dumps(out,indent=2))
print(out)
