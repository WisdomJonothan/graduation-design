import json,statistics
from pathlib import Path
r=Path('results')
def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def run(bias):
    p=r/f'eos-a4-subset-{bias}-20261130'
    pred=lines(p/'predictions.jsonl')
    tok=lines(p/'token_trace.jsonl')
    samples=json.loads((p/'samples.json').read_text())['textvqa_val']
    assert len(pred)==len(tok)==len(samples)==32
    assert all(x['failure'] is None for x in pred)
    assert all(x['effective_eos_id']==151645 and x['eos_bias']==bias for x in tok)
    summary=json.loads((p/'summary.json').read_text())
    return pred,tok,samples,summary['results']['textvqa_val']['exact_match,none']*100
ap,at,ad,ac=run(0)
bp,bt,bd,bc=run(2)
manifests=[json.loads((r/f'eos-a4-subset-{bias}-20261130'/'holdout_manifest.json').read_text()) for bias in (0,2)]
assert manifests[0]==manifests[1]
import random
assert manifests[0]['original_doc_ids']==sorted(random.Random(20261130).sample(range(1200,5000),128))[:32]
rows=[]
for i,(a,b,x,y,d,e) in enumerate(zip(ap,bp,at,bt,ad,bd)):
    assert a['doc_id']==b['doc_id']==d['doc_id']==e['doc_id']
    assert d['doc']==e['doc']
    assert d['doc']['question_id']==manifests[0]['question_ids'][i]
    assert x['input_ids']==y['input_ids'] and x['output_ids'][0]==y['output_ids'][0]
    xids,yids=x['output_ids'],y['output_ids']
    xe,ye=xids[-1]==151645,yids[-1]==151645
    assert yids[:-1]==xids[:len(yids)-1] and (ye or yids==xids)
    rows.append({'doc_id':a['doc_id'],'question':d['doc']['question'],'answers':d['doc']['answers'],'control':a['prediction'],'biased':b['prediction'],'control_tokens':len(xids),'biased_tokens':len(yids),'control_eos':xe,'biased_eos':ye,'control_score':d.get('exact_match'),'biased_score':e.get('exact_match'),'original_doc_id':manifests[0]['original_doc_ids'][i],'question_id':d['doc']['question_id']})
summary={'score':[ac,bc],'ending_eos':[sum(x[k] for x in rows) for k in ('control_eos','biased_eos')],'at_cap':[sum(x[k]==32 for x in rows) for k in ('control_tokens','biased_tokens')],'median_length':[statistics.median(x[k] for x in rows) for k in ('control_tokens','biased_tokens')],'changed':sum(x['control']!=x['biased'] for x in rows)}
import random
delta=[x['biased_score']-x['control_score'] for x in rows]
assert abs(statistics.mean(delta)*100-(bc-ac))<1e-8
rng=random.Random(2)
boot=sorted(statistics.mean(rng.choices(delta,k=len(delta)))*100 for _ in range(10000))
summary.update({'improved':sum(v>0 for v in delta),'worsened':sum(v<0 for v in delta),'paired_gain_95pct_bootstrap':[boot[250],boot[9749]],'bootstrap_scope':'descriptive within this fixed random batch'})
previous=json.loads((r/'eos-random128-audit-20261130.json').read_text())
matched=previous['rows'][:32]
assert [x['question_id'] for x in rows]==[x['question_id'] for x in matched]
summary['same32_noact_score']=[statistics.mean(x[k] for x in matched)*100 for k in ('control_score','biased_score')]
(r/'eos-a4-subset-audit-20261130.json').write_text(json.dumps({'summary':summary,'rows':rows},ensure_ascii=False,indent=2))
print(summary)
for x in rows:
    if x['control']!=x['biased']:
        print(x['doc_id'], repr(x['control']), '=>', repr(x['biased']), 'scores',x['control_score'],x['biased_score'])
