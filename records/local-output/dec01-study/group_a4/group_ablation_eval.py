"""Independent ablation entry; does not modify mapping.pt or current runner."""
import argparse,os,sys,runpy,json,hashlib
from pathlib import Path
import torch

def derive(mappings,kind):
 generator=torch.Generator(device='cpu').manual_seed(2);result={}
 for name in sorted(mappings):
  item=mappings[name]
  perm=torch.randperm(len(item['text']),generator=generator) if kind=='random-shared' else item['text'].clone()
  result[name]={**item,'shared':perm}
 return result

def selftest():
 from group_a4 import grouped
 from quantize.quantizer import UniformAffineQuantizer
 q=UniformAffineQuantizer(n_bits=4,symmetric=True,dynamic_method='per_token')
 m={'p':{'text':torch.arange(128-1,-1,-1),'shared':torch.arange(128)}}
 x=torch.randn(2,3,128,dtype=torch.bfloat16);x[0,0]=0
 for kind in ('random-shared','text-shared'):
  d=derive(m,kind);p=d['p']['shared']
  assert torch.equal(p,derive(m,kind)['p']['shared'])
  assert torch.equal(torch.sort(p).values,torch.arange(128))
  if kind=='text-shared':assert torch.equal(p,m['p']['text'])
  y=grouped(x,q,p)
  expected=q(x[...,p].reshape(2,3,2,64)).reshape_as(x)[...,torch.argsort(p)]
  assert torch.equal(y,expected) and torch.equal(grouped(x,q,p,bits=16),x)
 assert torch.equal(m['p']['shared'],torch.arange(128))
 print('ablation CPU exact regression passed')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path.home()/'masquant-repro'));p.add_argument('--kind',choices=['random-shared','text-shared']);p.add_argument('--mapping',default='/homeB/wujiaheng/masquant-group64-20261201/mapping.pt');p.add_argument('--output');p.add_argument('--cpu-test',action='store_true');p.add_argument('--author');p.add_argument('--plan');a=p.parse_args()
 root=Path(a.root).resolve();sys.path[:0]=[str(root),str(Path(a.author) if a.author else root/'author/masquant')]
 if a.cpu_test:selftest();raise SystemExit
 if not a.kind or not a.output:p.error('kind/output required')
 out=Path(a.output).resolve()
 if out.exists():raise FileExistsError(out)
 out.parent.mkdir(parents=True,exist_ok=True)
 import group_a4
 original=group_a4.install
 metadata={'kind':a.kind,'seed':2,'same_mapping_all_modalities':True,'mapping_source_sha256':hashlib.sha256(Path(a.mapping).read_bytes()).hexdigest(),'no_score_selection':True,'group':64,'frozen_weights_and_CMC':True}
 def install(model,variant,mappings):
  assert variant=='shared'
  derived=derive(mappings,a.kind)
  metadata['permutation_sha256']={n:hashlib.sha256(v['shared'].numpy().tobytes()).hexdigest() for n,v in derived.items()}
  return original(model,'shared',derived)
 group_a4.install=install
 if a.plan:
  import types,textvqa_by_manifest
  plan=Path(a.plan).resolve();ids=json.loads(plan.read_text())['original_doc_ids'];assert ids==sorted(set(ids))
  os.environ['STUDY_QUESTION_PLAN']=str(plan)
  facade=types.ModuleType('clip_holdout_eval')
  facade.evaluate_model=lambda path,model,output,limit:textvqa_by_manifest.evaluate_model(path,model,output,len(ids))
  sys.modules['clip_holdout_eval']=facade
  metadata['plan']=str(plan);metadata['question_count']=len(ids)
 else:metadata['question_count']=32
 sys.argv=['run_group_a4.py','evaluate','--root',str(root),'--mapping',a.mapping,'--variant','shared','--output',str(out)]
 try:runpy.run_path(str(root/'run_group_a4.py'),run_name='__main__')
 finally:
  target=out/'ablation.json' if out.exists() else out.with_suffix('.ablation.json')
  target.write_text(json.dumps(metadata,indent=2))
