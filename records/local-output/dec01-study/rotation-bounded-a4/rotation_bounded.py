"""Full MAS decoder adapter; run build, then eval. No author files edited."""
import argparse,hashlib,json,os,runpy,sys,types,shutil
from pathlib import Path
import torch
from safetensors import safe_open
from rotation_probe import rotate,quant,signs_for

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_save(obj,p):
 t=p.with_suffix('.tmp');torch.save(obj,t);t.replace(p)
def rotated(x,s,b):return rotate(x.float(),s.float(),b).to(x.dtype)

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['build','eval']);p.add_argument('--root',required=True);p.add_argument('--scales',required=True);p.add_argument('--white',required=True);p.add_argument('--work',required=True);p.add_argument('--output');p.add_argument('--seed',type=int,default=2);p.add_argument('--block',type=int,default=128)
 a=p.parse_args();root=Path(a.root).resolve();work=Path(a.work).resolve();work.mkdir(parents=True,exist_ok=True)
 modelpath=root/'models/Qwen2.5-VL-3B-Instruct';author=root/'author/masquant';sys.path[:0]=[str(root),str(author)]
 config={'model_index_sha':sha(modelpath/'model.safetensors.index.json'),'scales_sha':sha(a.scales),'white_sha':sha(a.white),'seed':a.seed,'block':a.block,'rank':.2,'source':'rotation_full.py','script_sha':sha(__file__),'quantizer_sha':sha(Path(__file__).with_name('rotation_probe.py')),'build_device':os.environ.get('ROT_BUILD_DEVICE','cpu'),'white_scope':'old regularized covariance transported as (T_old diag(s_old/s_new)) R; no new sampling','old_scales_sha':sha('/homeC/wujiaheng/masquant-repro/results/w4a4-work/training/Qwen2.5-VL-3B-Instruct-2epochs-w4a4--1116-013735.654106-split_scales/mas_parameters.pth'),'bf16_rounding':'inward','prepare_sha':sha(Path(__file__).with_name('prepare.py'))}
 manifest=work/'manifest.json'
 if manifest.exists():
  if json.loads(manifest.read_text())!=config:raise RuntimeError('Manifest mismatch; choose new work directory')
 else:manifest.write_text(json.dumps(config,indent=2))
 if a.stage=='build':
  device=os.environ.get('ROT_BUILD_DEVICE','cpu')
  if shutil.disk_usage(work).free<5*1024**3:raise RuntimeError('Need >=5GiB free for per-linear FP64 CMC checkpoints')
  from quantize.svd_utils import _svd,_low_rank
  scales=torch.load(a.scales,map_location='cpu',weights_only=True)
  white=torch.load(a.white,map_location='cpu',weights_only=True,mmap=True)['vision']
  index=json.loads((modelpath/'model.safetensors.index.json').read_text())['weight_map']
  old_scales=torch.load('/homeC/wujiaheng/masquant-repro/results/w4a4-work/training/Qwen2.5-VL-3B-Instruct-2epochs-w4a4--1116-013735.654106-split_scales/mas_parameters.pth',map_location='cpu',weights_only=True)
  count=0
  for i in range(36):
   for suffix in ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj'):
    name=f'model.language_model.layers.{i}.{suffix}';dst=work/(name+'.pt');count+=1
    if dst.exists():
     old=torch.load(dst,map_location='cpu',weights_only=True)
     assert old['manifest']==config and torch.isfinite(old['L']).all() and torch.isfinite(old['R']).all();continue
    key=f'model.layers.{i}.{suffix}.weight'
    with safe_open(modelpath/index[key],framework='pt',device='cpu') as f:w=f.get_tensor(key).to(device,torch.bfloat16)
    st=scales[i][suffix+'.text_smooth_scale'].to(w);sv=scales[i][suffix+'.vision_smooth_scale'].to(w)
    if (st==0).any() or (sv==0).any():raise RuntimeError('zero scale')
    signs=signs_for(w.shape[1],a.seed,device,w.dtype)
    wt=rotated(w*st,signs,a.block);wv=rotated(w*sv,signs,a.block)
    delta=(wv-quant(wt)).T.double()
    old_sv=old_scales[i][suffix+'.vision_smooth_scale'].double()
    ratio=old_sv/sv.double()
    base=white[name].double()
    t=rotate(base*ratio,signs.double(),a.block)
    # Verify the Gram quadratic form using two deterministic vectors and an independently
    # evaluated transpose rotation H D on each test row before applying the old factor.
    g=torch.Generator().manual_seed(i+129)
    probes=torch.randn(2,base.shape[-1],dtype=torch.float64,generator=g)
    rhs=base@((rotate(probes,torch.ones_like(ratio),a.block)*signs.double()*ratio).T)
    lhs=t@probes.T
    resid=float((lhs-rhs).norm()/rhs.norm().clamp_min(1e-30))
    assert resid<1e-10
    with open(work/'whitening-checks.jsonl','a') as log:
     log.write(json.dumps(dict(module=name,fp64_relative_factor_application_error=resid))+'\n')
    u,s,v=_svd(t,delta);l,r,rank=_low_rank(u,s,v,t,.2,torch.float64)
    assert torch.isfinite(l).all() and torch.isfinite(r).all()
    atomic_save({'L':l.cpu(),'R':r.cpu(),'rank':rank,'manifest':config},dst)
    print('CMC',count,216,name,rank,flush=True)
    del w,st,sv,wt,wv,delta,t,u,s,v,l,r
    if device=='cuda':torch.cuda.empty_cache()
  assert count==216
  (work/'complete.json').write_text(json.dumps({'modules':count,'manifest':config}))
  return
 if not (work/'complete.json').exists():raise RuntimeError('Build incomplete')
 if not a.output:p.error('--output required for eval')
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
 from quantize.int_linear import QuantLinear
 import main as author_main
 def evaluate(llm,args,logger):
  eval_scales=torch.load(a.scales,map_location='cpu',weights_only=True)
  model=llm.model.to('cuda').eval();mods=[]
  for name,m in model.named_modules():
   if not isinstance(m,QuantLinear):continue
   m.register_buffer('rot_signs',signs_for(m.in_features,a.seed,m.weight.device,m.weight.dtype))
   if not name.endswith('mlp.down_proj'):
    _,suffix=name.split('.layers.',1); layer_no,suffix=suffix.split('.',1)
    for mode in ('vision','text'):
     live=getattr(m,mode+'_smooth_scale')
     assert torch.equal(live.detach().cpu(),eval_scales[int(layer_no)][suffix+'.'+mode+'_smooth_scale'])
   m.q_weight=quant(rotated(m.weight*m.text_smooth_scale,m.rot_signs,a.block))
   f=work/(name+'.pt')
   if f.exists():
    d=torch.load(f,map_location='cpu',weights_only=True);m.Lv=d['L'].to(m.weight);m.Rv=d['R'].to(m.weight)
   else:
    assert name.endswith('mlp.down_proj');m.Lv=None;m.Rv=None
   m.rotation_mode='quant'
   def forward(self,x,multi_modal_mask=None):
    if self.rotation_mode=='plain':return torch.nn.functional.linear(x,self.weight,self.bias)
    if multi_modal_mask is None or x.shape[1]==1:
     masks=[torch.zeros_like(x,dtype=torch.bool),torch.zeros_like(x,dtype=torch.bool),torch.ones_like(x,dtype=torch.bool)]
    else:masks=multi_modal_mask
    y=torch.zeros((*x.shape[:-1],self.out_features),device=x.device,dtype=x.dtype)
    for idx,scale in ((0,self.audio_smooth_scale),(1,self.vision_smooth_scale),(2,self.text_smooth_scale)):
     mask=masks[idx]
     if mask is None or not mask.any():continue
     z=rotated(torch.where(mask,x,0)/scale,self.rot_signs,a.block)
     if self.rotation_mode=='unquant':
      val=torch.nn.functional.linear(z,rotated(self.weight*scale,self.rot_signs,a.block))
     else:
      val=torch.nn.functional.linear(quant(z),self.q_weight)
      if idx==1 and self.Lv is not None:val=val+(z@self.Lv)@self.Rv
     y=y+val
    if self.bias is not None:y=y+self.bias
    return y
   m.forward=types.MethodType(forward,m);mods.append(m)
  assert len(mods)==252 and sum(m.Lv is not None for m in mods)==216
  original_generate=model.generate;checked=False
  def generate(*pa,**kw):
   nonlocal checked
   if not checked:
    inp={k:v for k,v in kw.items() if k in ('input_ids','attention_mask','pixel_values','image_grid_thw','pixel_values_videos','video_grid_thw','second_per_grid_ts')}
    try:
     with torch.inference_mode():
      for m in mods:m.rotation_mode='plain'
      ref=model(**inp,use_cache=False).logits[:,-1].float()
      for m in mods:m.rotation_mode='unquant'
      got=model(**inp,use_cache=False).logits[:,-1].float()
      rel=float((got-ref).norm()/ref.norm().clamp_min(1e-12));cos=float(torch.nn.functional.cosine_similarity(got,ref).mean())
      report={'same_wrapper_unquantized_rotation_relative_logit_error':rel,'cosine':cos,'passed':bool(torch.isfinite(got).all()) and rel<.05,'threshold':.05,'scope':'first formal prompt BF16 accumulated error gate, not FP16 FA2 equivalence'}
      (out/'bf16_equivalence.json').write_text(json.dumps(report,indent=2))
      if not report['passed']:raise RuntimeError('BF16 equivalent transform gate failed; inspect noquant before evaluation')
    finally:
     for m in mods:m.rotation_mode='quant'
    checked=True
   return original_generate(*pa,**kw)
  model.generate=generate
  from clip_holdout_eval import evaluate_model
  evaluate_model(str(modelpath),model,out,32)
 author_main.evaluate=evaluate
 os.environ['inference_mode']='split_scales';os.environ['DECODE_CACHE']='1';os.environ['EOS_BIAS']='0'
 sys.argv=['infer_mas.py','--model',str(modelpath),'--net','qwen2.5-vl-3b','--mode','infer','--wbits','4','--abits','4','--quantize','--rank','0','--scales_path',str(Path(a.scales).resolve()),'--output_dir',str(work/'author-loader')]
 os.chdir(author);runpy.run_path(str(author/'infer_mas.py'),run_name='__main__')
if __name__=='__main__':main()
