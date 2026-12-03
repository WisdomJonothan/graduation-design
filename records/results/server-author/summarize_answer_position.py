import json,math
from pathlib import Path
from statistics import median,mean
root=Path('results/answer-position')
rs=[json.loads((root/'a8cal-prefill'/f'probe-{i}.json').read_text()) for i in range(16)]
assert all(len(r['layers'])==36 for r in rs)
assert all(math.isfinite(x) for r in rs for x in (r['kl_bf16_quant'],r['bf16_token_probability']))
out={'samples':16,'scope':'Last prompt token; same first16 TextVQA validation items; prefill only; not answer accuracy',
'first_token_matches':sum(r['first_token_match'] for r in rs),
'median_kl_bf16_quant':median(r['kl_bf16_quant'] for r in rs),
'median_bf16_first_token_probability':median(r['bf16_token_probability'] for r in rs),
'median_bf16_first_token_rank':median(r['bf16_token_rank'] for r in rs),'layers':[]}
for layer in range(36):
 a=[r['layers'][layer] for r in rs]
 out['layers'].append({'layer':layer,**{k:median(r[k] for r in a) for k in ('norm_ratio','relative_rmse','cosine')}})
(root/'last_token_summary.json').write_text(json.dumps(out,indent=2))
print({k:v for k,v in out.items() if k!='layers'})
print([r for r in out['layers'] if r['layer'] in (0,1,2,3,7,15,23,35)])
