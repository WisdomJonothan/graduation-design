import json,statistics
from pathlib import Path
root=Path('results')
groups={'BF16':'activation-bits-bf16-20261130','A4':'eos-a4-subset-0-20261130','A6':'activation-bits-6-20261130','A8':'activation-bits-8-20261130','noact':'eos-random128-0-20261130','A6 matched':'matched-bits-6-20261130','A8 matched':'matched-bits-8-20261130','A4 with A6 calibration':'cross-a4-6-20261130','A4 with A8 calibration':'cross-a4-8-20261130','9 A4 layers':'mixed-a4a6-9-20261130','18 A4 layers':'mixed-a4a6-18-20261130','27 A4 layers':'mixed-a4a6-27-20261130'}
def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]
def load(folder):
    p=root/folder
    m=json.loads((p/'holdout_manifest.json').read_text())['question_ids'][:32]
    pred=lines(p/'predictions.jsonl')[:32]
    logs=lines(p/'token_trace.jsonl')[:32]
    docs=json.loads((p/'samples.json').read_text())['textvqa_val'][:32]
    assert len(set(m))==len(pred)==len(logs)==len(docs)==32
    for i,(d,t,s) in enumerate(zip(pred,logs,docs)):
        assert d['doc_id']==s['doc_id']==i and d['failure'] is None
        assert t['effective_eos_id']==151645 and t['eos_bias']==0 and t['use_cache']
        assert m[i]==s['doc']['question_id']
    return m,pred,logs,docs
data={name:load(folder) for name,folder in groups.items()}
ids,_,ref,docs=data['BF16']
summary={};rows=[]
for name,(questions,pred,logs,samples) in data.items():
    assert questions==ids
    assert all(a['input_ids']==b['input_ids'] for a,b in zip(ref,logs))
    for i,(d,t,s) in enumerate(zip(pred,logs,samples)):
        assert docs[i]['doc']==s['doc']
        tok=t['output_ids']
        rows.append(dict(group=name,question_id=ids[i],question=s['doc']['question'],answers=s['doc']['answers'],prediction=d['prediction'],first_token_match=tok[0]==ref[i]['output_ids'][0],ends_eos=tok[-1]==151645,length=len(tok),score=s['exact_match']))
    v=rows[-32:]
    summary[name]={'score':100*statistics.mean(x['score'] for x in v),'positive_scores':sum(x['score']>0 for x in v),'first_token_matches':sum(x['first_token_match'] for x in v),'ended_eos':sum(x['ends_eos'] for x in v),'at_cap':sum(x['length']==32 for x in v),'median_length':statistics.median(x['length'] for x in v)}
for count in (9,18,27):
    meta=json.loads((root/f'mixed-a4a6-{count}-20261130'/'probe_metadata.json').read_text())
    assert len(meta['a4_layers'])==count and meta['other_activation_bits']==6
    summary[f'{count} A4 layers']['a4_layers']=meta['a4_layers']
    summary[f'{count} A4 layers']['mean_linear_activation_bits']=(4*count+6*(36-count))/36
(root/'mixed-a4a6-audit-20261130.json').write_text(json.dumps({'summary':summary,'rows':rows,'scope':'Same 32 TextVQA questions. A6 and A8 change activation bits at inference from the original W4A4 configuration, preserving calibration and CMC. Matched groups use checkpoints calibrated at their own inference bit width with their paired CMC. The cross groups use W4A4 inference with calibration products and matched CMC from A6 or A8. Mixed groups use original A6 calibration and CMC, then switch the selected blocks to A4 at inference. No EOS bias.'},ensure_ascii=False,indent=2))
print(json.dumps(summary,indent=2))
