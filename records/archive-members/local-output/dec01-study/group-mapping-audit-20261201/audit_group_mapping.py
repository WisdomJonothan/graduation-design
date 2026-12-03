import torch,json
from pathlib import Path
from statistics import median
torch.set_num_threads(2)
p=Path('/homeB/wujiaheng/masquant-group64-20261201/mapping.pt')
d=torch.load(p,map_location='cpu',weights_only=True);rows=[];nchannels=0;payload=0
for name,m in d['mappings'].items():
 n=len(m['shared']);nchannels+=n
 for v in m.values():
  if isinstance(v,torch.Tensor):payload+=v.numel()*v.element_size()
 def corr(a,b):
  x=torch.argsort(a).double();y=torch.argsort(b).double()
  return float(torch.corrcoef(torch.stack((x,y)))[0,1])
 r={'name':name,'channels':n,'text_samples':m['text_samples'],'image_samples':m['image_samples'],'fallback':m['fallback']}
 for a,b in [('text','image'),('shared','text'),('shared','image')]:
  r[a+'_'+b+'_spearman']=corr(m[a],m[b])
  r[a+'_'+b+'_top64_overlap']=len(set(m[a][:64].tolist())&set(m[b][:64].tolist()))/64
  r[a+'_'+b+'_same_group_fraction']=float((torch.argsort(m[a])//64==torch.argsort(m[b])//64).float().mean())
 for energy in ('text','image'):
  e=m[energy+'_energy']
  for order in ('contiguous','text','image','shared'):
   values=e if order=='contiguous' else e[m[order]]
   groups=values.reshape(-1,64)
   r[energy+'_'+order+'_mean_group_range']=float((groups.max(-1).values-groups.min(-1).values).mean())
   r[energy+'_'+order+'_mean_neighbor_gap']=float((values[1:]-values[:-1]).abs().mean())
 rows.append(r)
out=Path('results/group-mapping-audit-20261201');out.mkdir(exist_ok=True)
numeric=[k for k,v in rows[0].items() if isinstance(v,(float,int))]
summary={'modules':len(rows),'down_without_image':[r['name'] for r in rows if r['image_samples']==0],'channels_sum':nchannels,'file_bytes':p.stat().st_size,'tensor_payload_bytes':payload,'shared_perm_inverse_runtime_bytes':nchannels*8*2,'modal_perm_inverse_runtime_bytes':nchannels*8*4,'group_scale_count_per_token':nchannels//64,'baseline_scale_count_per_token':len(rows),'all_modules_medians':{k:median(r[k] for r in rows) for k in numeric},'exclude_down_medians':{k:median(r[k] for r in rows if r['image_samples']>0) for k in numeric},'scope':'energy-summary homogeneity, not actual token group quant error'}
(out/'rows.json').write_text(json.dumps(rows,indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
