import json,math,statistics,tarfile,hashlib
from pathlib import Path
r=Path('results');a=json.loads((r/'a4-range-gradient16-baseline-20261118/samples.json').read_text());b=json.loads((r/'a4-range-gradient16-detached-20261118/samples.json').read_text());rows=[]
def norm(g):return math.sqrt(sum(x*x for x in g))
def share(g):return max(x*x for x in g)/sum(x*x for x in g)
for x,y in zip(a,b):
 g=x['vision_oproj_gradient_channels'];h=y['vision_oproj_gradient_channels']
 rows.append({'sample':x['sample_index'],'forward_exact':x['quant_out_sha256']==y['quant_out_sha256'],'loss_exact':x['block_loss']==y['block_loss'],'expected_scale_unchanged':x['scale_unchanged_after_expected_truncation'] and y['scale_unchanged_after_expected_truncation'],'baseline_norm':norm(g),'detached_norm':norm(h),'norm_ratio':norm(g)/norm(h),'baseline_max_channel_share':share(g),'detached_max_channel_share':share(h),'baseline_dominant_channel':max(range(len(g)),key=lambda i:abs(g[i])),'image_absmax_channel1430_fraction':x['support']['activation_absmax_channel1430_fraction'],'step_min':x['support']['step_after_trunc_min'],'step_max':x['support']['step_after_trunc_max'],'step_clamp_low':x['support']['step_below_1e5_fraction'],'step_clamp_high':x['support']['step_above_1e4_fraction'],'text_grad_norm':norm(x['parts']['text']['gradient']),'vision_grad_norm':norm(x['parts']['weighted_vision']['gradient'])})
assert len(rows)==16 and all(x['forward_exact'] and x['loss_exact'] and x['expected_scale_unchanged'] for x in rows)
summary={'n':len(rows),'all_forward_loss_exact':True,'scope':'fixed saved originalA4 scales, no reuse copy, author preforward truncation, first16 calibration samples, no updates; only layer1 o_proj activation quantizer range gradient detached','paired':rows}
for k in ['baseline_norm','detached_norm','norm_ratio','baseline_max_channel_share','detached_max_channel_share','image_absmax_channel1430_fraction','step_min','step_max','text_grad_norm']:
 v=[x[k] for x in rows];summary[k]={'min':min(v),'median':statistics.median(v),'max':max(v)}
(r/'a4-range-gradient16-summary-20261118.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='paired'},indent=2))
paths=list(r.glob('a4-range-gradient*-20261118'))+list(r.glob('a4-range-gradient*20261118.log'))+list(r.glob('a4-range-gradient*20261118.json'))+list(Path('.').glob('*range_gradient*'))
p=Path('a4-range-gradient-20261118.tar.gz')
with tarfile.open(p,'w:gz') as t:
 for f in paths:t.add(f)
print('ARCHIVE',p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
