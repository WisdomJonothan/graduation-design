"""Choose per-output-channel W4 clipping by joint image/text error under the existing CMC."""
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from statistics import mean

root=Path(__file__).resolve().parent
probe=root/'experiment_3_layer_probe.py'
ns={'__file__':str(probe)}
exec(compile(probe.read_text().split('\nrecords={}',1)[0],str(probe),'exec'),ns)
torch.set_num_threads(3)
spec=json.loads((root/'phase128-draw2-seed4/registered.json').read_text())['arms']['mean']
load=lambda key:torch.load(spec[key],map_location='cpu',weights_only=True,mmap=True)
scales=load('scales')
banks=load('cmc')['vision']
orders=load('mapping')['mappings']
ns['trace_path']=root/'experiment-5-draw2-traces'
train=ns['rows'](range(4))
test=ns['rows'](range(4,8))
ns['trace_path']=Path('/homeB/wujiaheng/masquant-budget-20261202/traces-v3')
external=ns['rows'](range(96,128))
grid=[1.,.98,.95,.92,.88,.84,.80]
report={}
choices={}
for name in ns['names']:
    weight=ns['load_weight'](ns['model'],ns['weight_index'],name,'cpu')
    st,sv=ns['active_scales'](scales,name,weight)
    matrix=(weight*st).bfloat16()
    maximum=matrix.abs().amax(1,keepdim=True)
    bank=banks[name]
    rank=max(32,int(.2*min(weight.shape)))
    def prepare(inputs):
        result=[]
        for x,scale,mode in zip(inputs,(st,sv),('text','image')):
            original=F.linear(x.float(),weight.float())
            z=(x.float()/scale.float()).bfloat16()
            q=ns['grouped'](z,ns['activation'],orders[name][mode],64,4).float()
            target=original
            if mode=='image':
                target=original-ns['low_rank'](z.float(),bank,rank)
            result.append((q,target,original.square().mean().clamp_min(1e-12)))
        return result
    def errors(w,data):
        return torch.stack([(F.linear(q,w.float())-target).square().mean(0)/power
                            for q,target,power in data])
    def quantize(ratio):
        bound=(maximum.float()*ratio).bfloat16()
        return ns['weight_quant'](matrix.clamp(-bound,bound)).float()
    fit=prepare(train[name])
    candidates=torch.stack([errors(quantize(v),fit) for v in grid])
    index=candidates.mean(1).argmin(0)
    choices[name]=index.byte()
    baseline=quantize(1.)
    selected=quantize(torch.tensor(grid)[index,None])
    stats={}
    for label,inputs in [('fit',fit),('holdout',prepare(test[name])),('draw2',prepare(external[name]))]:
        before=errors(baseline,inputs).mean(1)
        after=errors(selected,inputs).mean(1)
        assert torch.isfinite(after).all()
        stats[label]=dict(before=before.tolist(),after=after.tolist(),
                          relative_reduction_pct=float(100*(1-after.mean()/before.mean())))
    report[name]=dict(stats=stats,histogram=torch.bincount(index,minlength=len(grid)).tolist())
    print(name,{k:round(v['relative_reduction_pct'],3) for k,v in stats.items()},flush=True)
summary={}
for key in ('fit','holdout','draw2'):
    gains=[r['stats'][key]['relative_reduction_pct'] for r in report.values()]
    summary[key]=dict(mean_relative_reduction_pct=mean(gains),improved=sum(v>0 for v in gains))
torch.save(choices,root/'dec15-draw2-refit-indices.pt')
(root/'dec15-draw2-refit.json').write_text(json.dumps(dict(grid=grid,summary=summary,details=report),indent=2))
print(summary)

