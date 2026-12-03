"""Paired RTN W4A4 / fixed block128 Hadamard RTN; native EOS, same32 tasks."""
import os,sys,json,types,runpy,argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from rotation_probe import rotate,signs_for,quant

from global_orthogonal import global_transform as rot, cpu_test as global_cpu_test

def cpu_test(author):
 sys.path.insert(0,str(author))
 from quantize.quantizer import UniformAffineQuantizer
 torch.manual_seed(2)
 checks=[]
 for shape,method in [((256,128),'per_channel'),((2,7,128),'per_token')]:
  x=torch.randn(shape,dtype=torch.bfloat16)
  q=UniformAffineQuantizer(n_bits=4,symmetric=True,dynamic_method=method,group_size=0)
  expected=q(x);actual=quant(x)
  assert torch.equal(actual,expected)
  checks.append({'shape':shape,'quantizer_exact':True})
 x=torch.randn(2,7,128,dtype=torch.float64);w=torch.randn(256,128,dtype=torch.float64)
 signs=signs_for(128,2,'cpu',torch.float64)
 torch.testing.assert_close(rotate(x,signs,128)@rotate(w,signs,128).T,x@w.T,rtol=1e-10,atol=1e-10)
 return {'quantizer_regression':checks,'float64_equivalence':True}

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path.home()/'masquant-repro'));p.add_argument('--variant',choices=['rtn-global'],default='rtn-global');p.add_argument('--output');p.add_argument('--cpu-test',action='store_true');p.add_argument('--author');a=p.parse_args()
 root=Path(a.root).resolve();author=Path(a.author) if a.author else root/'author/masquant'
 if a.cpu_test:print(json.dumps({'quantizer':cpu_test(author),'global_transform':global_cpu_test()}));return
 if not a.variant or not a.output:p.error('variant/output required')
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
 sys.path[:0]=[str(root),str(author)]
 from quantize.int_linear import QuantLinear
 import main as author_main
 def evaluate(llm,args,logger):
  model=llm.model.cuda().eval();modules=[];audit=[]
  for name,m in model.named_modules():
   if not isinstance(m,QuantLinear):continue
   for field in ('text_smooth_scale','vision_smooth_scale','audio_smooth_scale','all_in_one_smooth_scale'):
    setattr(m,field,torch.ones_like(getattr(m,field)))
   m.Lv=m.Rv=m.La=m.Ra=None
   m.register_buffer('rotation_signs',signs_for(m.in_features,2,m.weight.device,m.weight.dtype))
   wr=rot(m.weight,m.rotation_signs) if a.variant=='rtn-global' else m.weight
   m.q_weight=m.weight_quantizer(wr)
   assert torch.equal(m.q_weight,quant(wr))
   assert all(torch.equal(getattr(m,f),torch.ones_like(getattr(m,f))) for f in ('text_smooth_scale','vision_smooth_scale','audio_smooth_scale'))
   m.probe_mode='quant'
   def forward(self,x,multi_modal_mask=None):
    if self.probe_mode=='plain':return F.linear(x,self.weight,self.bias)
    z=rot(x,self.rotation_signs) if a.variant=='rtn-global' else x
    if self.probe_mode=='unquant':
     w=rot(self.weight,self.rotation_signs) if a.variant=='rtn-global' else self.weight
     return F.linear(z,w,self.bias)
    return F.linear(self.act_quantizer(z),self.q_weight,self.bias)
   m.forward=types.MethodType(forward,m);modules.append(m)
   audit.append({'name':name,'wbits':m.weight_quantizer.n_bits,'abits':m.act_quantizer.n_bits,'all_scales_one':True,'cmc':False,'same_branch_policy':'single GEMM all tokens; masks irrelevant when scale1'})
  assert len(modules)==252 and all(m.Lv is None and m.La is None for m in modules)
  assert all(m.weight_quantizer.n_bits==m.act_quantizer.n_bits==4 for m in modules)
  (out/'quantization_audit.json').write_text(json.dumps(audit,indent=2))
  old=model.generate;checked=False
  def generate(*pa,**kw):
   nonlocal checked
   if not checked:
    inp={k:v for k,v in kw.items() if k in ('input_ids','attention_mask','pixel_values','image_grid_thw','pixel_values_videos','video_grid_thw','second_per_grid_ts')}
    try:
     with torch.inference_mode():
      for m in modules:m.probe_mode='plain'
      ref=model(**inp,use_cache=False).logits[:,-1].float()
      for m in modules:m.probe_mode='unquant'
      got=model(**inp,use_cache=False).logits[:,-1].float()
      error=float((got-ref).norm()/ref.norm().clamp_min(1e-12))
      report={'relative_error':error,'cosine':float(F.cosine_similarity(got,ref).mean()),'max_abs':float((got-ref).abs().max()),'threshold':.05,'finite':bool(torch.isfinite(got).all()),'scope':'same decoder wrapper BF16 noquant first-prompt gate'}
      torch.save({'reference':ref.cpu(),'transformed':got.cpu()},out/'noquant_gate_logits.pt')
      (out/'noquant_gate.json').write_text(json.dumps(report,indent=2))
      if not report['finite'] or error>=.05:raise RuntimeError('Noquant equivalence gate failed; never auto-relax')
    finally:
     for m in modules:m.probe_mode='quant'
    checked=True
   return old(*pa,**kw)
  model.generate=generate
  (out/'manifest.json').write_text(json.dumps({'variant':a.variant,'eval_module':os.environ.get('EVAL_MODULE','clip_holdout_eval'),'eval_limit':int(os.environ.get('EVAL_LIMIT','32')),'seed':2,'transform':'signed H2048 or signed DCT43 x H256','scales':'all ones overwritten and asserted','cmc_count':0,'linear_count':252,'eos_bias':0,'max_new_tokens':128,'quantizer':'author symmetric output-channel weight/token activation W4A4','base_model':str(root/'models/Qwen2.5-VL-3B-Instruct')},indent=2))
  import importlib
  evaluate_model=importlib.import_module(os.environ.get('EVAL_MODULE','clip_holdout_eval')).evaluate_model
  evaluate_model(str(root/'models/Qwen2.5-VL-3B-Instruct'),model,out,int(os.environ.get('EVAL_LIMIT','32')))
 author_main.evaluate=evaluate
 os.environ['inference_mode']='split_scales';os.environ['EOS_BIAS']='0';os.environ['DECODE_CACHE']='1'
 scales=next((root/'results/w4a4-work/training').rglob('mas_parameters.pth'))
 sys.argv=['infer_mas.py','--model',str(root/'models/Qwen2.5-VL-3B-Instruct'),'--net','qwen2.5-vl-3b','--mode','infer','--wbits','4','--abits','4','--quantize','--rank','0','--scales_path',str(scales),'--output_dir',str(out/'loader')]
 os.chdir(author);runpy.run_path(str(author/'infer_mas.py'),run_name='__main__')
if __name__=='__main__':main()
