import json,statistics
from pathlib import Path
r=Path('results')
def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def run(folder,bias):
    p=r/folder
    pred=lines(p/'predictions.jsonl')
    tok=lines(p/'token_trace.jsonl')
    samples=json.loads((p/'samples.json').read_text())['textvqa_val']
    assert len(pred)==len(tok)==len(samples)==32
    assert all(x['failure'] is None for x in pred)
    assert all(x['effective_eos_id']==151645 and x['eos_bias']==bias and x['use_cache'] for x in tok)
    summary=json.loads((p/'summary.json').read_text())
    return pred,tok,samples,summary['results']['textvqa_val']['exact_match,none']*100
all_results={}
for count,control in [(0,'matched-bits-6-20261130'),(9,'mixed-a4a6-9-20261130')]:
    intervention=f'mixed-eos-{count}-20261130'
    ap,at,ad,ac=run(control,0)
    bp,bt,bd,bc=run(intervention,2)
    manifests=[json.loads((r/folder/'holdout_manifest.json').read_text()) for folder in (control,intervention)]
    assert manifests[0]==manifests[1]
    old_meta=json.loads((r/control/'probe_metadata.json').read_text())
    new_meta=json.loads((r/intervention/'probe_metadata.json').read_text())
    assert new_meta['a4_layers']==old_meta.get('a4_layers',[]) and len(new_meta['a4_layers'])==count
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
    all_results[str(count)]={'summary':summary,'rows':rows,'a4_layers':new_meta['a4_layers']}
(r/'mixed-eos-audit-20261130.json').write_text(json.dumps(all_results,ensure_ascii=False,indent=2))
print(json.dumps({k:v['summary'] for k,v in all_results.items()},indent=2))
