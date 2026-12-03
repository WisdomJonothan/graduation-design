import torch,json,math
from pathlib import Path
from statistics import median
torch.set_num_threads(2)
root=Path('results/decoder-branch-probe')
summary={}
for label,refname,qname in [('sdpa_vs_fa2','native-fa2','native-sdpa'),('a4_vs_sdpa','native-sdpa','a8cal-a4')]:
 rows=[]; dist=[]
 for i in range(16):
  ref=torch.load(root/refname/f'raw-{i}.pt',map_location='cpu',weights_only=True)
  q=torch.load(root/qname/f'raw-{i}.pt',map_location='cpu',weights_only=True)
  assert torch.equal(ref['input_ids'],q['input_ids'])
  for variant,raw in ((refname,ref),(qname,q)):
   for layer in (2,3,4):
    v=raw['vectors']
    assert torch.equal(v[f'{layer}:input']+v[f'{layer}:attention'],v[f'{layer}:after_attention'])
    assert torch.equal(v[f'{layer}:after_attention']+v[f'{layer}:mlp'],v[f'{layer}:output'])
  logp=ref['logits'].log_softmax(-1);logq=q['logits'].log_softmax(-1);token=int(ref['logits'].argmax())
  dist.append({'doc_id':i,'kl':float((logp.exp()*(logp-logq)).sum()),'match':int(q['logits'].argmax())==token,'reference_token_probability':float(logq[token].exp()),'reference_token_rank':1+int((q['logits']>q['logits'][token]).sum())})
  for key,b0 in ref['vectors'].items():
   a=q['vectors'][key].float();b=b0.float();layer=int(key.split(':')[0])
   row={'doc_id':i,'point':key,'relative_rmse':float((a-b).norm()/b.norm().clamp_min(1e-12)),
     'cosine':float(torch.nn.functional.cosine_similarity(a,b,dim=0)),
     'norm_ratio':float(a.norm()/b.norm().clamp_min(1e-12))}
   if layer in (2,3,4):
    inp=ref['vectors'][f'{layer}:input'].float()
    row['error_in_reference_input_norm']=float((a-b).norm()/inp.norm().clamp_min(1e-12))
   rows.append(row)
 aggregate={}
 for key in ref['vectors']:
  rs=[r for r in rows if r['point']==key]
  aggregate[key]={k:median(r[k] for r in rs) for k in rs[0] if k not in ('doc_id','point')}
 summary[label]={'samples':16,'first_token_matches':sum(r['match'] for r in dist),'median_kl':median(r['kl'] for r in dist),'points':aggregate,'logit_per_sample':dist}
 (root/f'{label}-detail.json').write_text(json.dumps(rows,indent=2))
(root/'summary.json').write_text(json.dumps(summary,indent=2))
for label,d in summary.items():
 print(label,'matches',d['first_token_matches'],'KL',d['median_kl'])
 for layer in (2,3,4):
  print(layer,{stage:round(d['points'][f'{layer}:{stage}']['relative_rmse'],4) for stage in ('input','attention','after_attention','mlp','output')})
