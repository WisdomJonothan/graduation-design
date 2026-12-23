from pathlib import Path as P
import os,sys,json,hashlib,time,argparse
from statistics import mean
from unittest.mock import patch
import torch
ROOT=P('/homeC/wujiaheng/masquant-repro')
MODEL=ROOT/'models/Qwen2.5-VL-3B-Instruct'
BASE=P('/homeB/wujiaheng')
HOME=P(__file__).resolve().parent.parent
sys.path.insert(0,str(HOME))
os.chdir(HOME)
ap=argparse.ArgumentParser()
ap.add_argument('arm',choices=['bf','mas','split','mas2','splitbf'])
ap.add_argument('output',type=P)
ap.add_argument('--case', choices=['small','real','real_next'],required=True)
opt=ap.parse_args()
out=(P(__file__).resolve().parent/opt.output).resolve()
rows=json.loads(P('real/dev.json').read_text())
assert len(rows)==64 and all(r['split']=='real' for r in rows)
torch.set_num_threads(3)
torch.cuda.set_per_process_memory_fraction(0.90)
torch.manual_seed(2)
def atom(name,value):
 p=out/(name+'.tmp')
 p.write_text(json.dumps(value,indent=2,allow_nan=False));p.replace(out/name)
def digest(b):
 return hashlib.sha256(b''.join(b[n].cpu().numpy().tobytes() for n in ['input_ids','attention_mask','pixel_values','image_grid_thw'])).hexdigest()
def stats(items):
 def rate(k):return 100*mean(r[k] for r in items)
 return dict(n=len(items),pair=rate('pair'),a=rate('ok_a'),b=rate('ok_b'),sign=rate('sign'),D=mean(r['D'] for r in items))
@torch.inference_mode()
def run(model):
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
 model.eval()
 from transformers import LogitsProcessor,LogitsProcessorList
 start=time.time();case=opt.case
 eos=tuple(json.loads((MODEL/'generation_config.json').read_text())['eos_token_id'])
 assert set(eos)=={151643,151645}
 stop=tok.token_to_id('<|im_end|>');assert stop in eos
 entries=json.loads((HOME/case/'dev.json').read_text())
 assert len(entries)==(128 if case=='real_next' else 64)
 def decode(x):return tok.decode(x,skip_special_tokens=True).strip()
 def norm(s):return ' '.join(s.lower().split())
 def read(a):
  return {(v['id'],v['side']):v for v in map(json.loads,(HOME/'choice23'/('trace-'+case+'-'+a)/'rows.jsonl').read_text().splitlines())}
 teacher=read('splitbf' if opt.arm=='split' else 'bf');quant=read(opt.arm)
 results=[]
 for r in entries:
  for side in 'ab':
   key=r['id'];ref=teacher[key,side];q=quant[key,side]
   if not ref['accepted'] or q['accepted']:continue
   ids=ref['free']['ids'];old=q['free']['ids']
   j=next(i for i,(a,b) in enumerate(zip(ids,old)) if a!=b)
   pack=torch.load(HOME/case/(key+'.pt'),map_location='cpu',weights_only=True)[side]
   assert digest(pack)==ref['source']==q['source']
   b={k:v.cuda() for k,v in pack.items()};n=b['input_ids'].shape[1]
   class Change(LogitsProcessor):
    def __call__(self,input_ids,scores):
     if input_ids.shape[1]!=n+j:return scores
     assert input_ids[0,n:].tolist()==old[:j] and int(scores.argmax())==old[j]
     a=scores[0];v=a[ids[j]]
     self.rank=1+int((a>v).sum());self.tie=int((a==v).sum())
     self.alt=int(a.clone().index_fill(0,a.new_tensor([old[j]],dtype=torch.long),-torch.inf).argmax())
     z=torch.full_like(scores,-torch.inf);z[0,ids[j] if self.oracle else self.alt]=0
     return z
   def play(oracle):
    change=Change();change.oracle=oracle
    g=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=16 if case=='small' else 32,use_cache=True,repetition_penalty=1.,temperature=None,top_k=None,top_p=None,logits_processor=LogitsProcessorList([change]))
    ans=decode(g[0,n:].tolist())
    return change,dict(text=ans,ok=ans==r[side] if case=='small' else norm(ans) in r['accepted'][int(side=='b')])
   hit,a=play(True);d=a if hit.alt==ids[j] else play(False)[1]
   item=dict(id=key,side=side,canonical=ids==ref['yes']['ids'],position=j,stop=ids[j] in eos,rank=hit.rank,ties=hit.tie,teacher=a,runner=d)
   results.append(item)
   with (out/'rows.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
 def stats(xs):return dict(n=len(xs),teacher=sum(x['teacher']['ok'] for x in xs),runner=sum(x['runner']['ok'] for x in xs))
 atom('done.json',dict(all=stats(results),canonical=stats([x for x in results if x['canonical']]),seconds=time.time()-start))



if opt.arm in ('bf','split','splitbf'):
 out.mkdir(exist_ok=False)
 if opt.arm=='bf':
  sys.path.insert(0,str(ROOT/'author/masquant'))
  from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration as Q
  net=Q.from_pretrained(str(MODEL),torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',local_files_only=True).cuda().eval()
 elif opt.arm=='split':
  from split_loader import load_split
  net=load_split(MODEL)
 else:
  from transformers import Qwen2_5_VLForConditionalGeneration as Q
  from split_loader import _enable_native_calls
  net=_enable_native_calls(Q.from_pretrained(str(MODEL),dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval())
 run(net)
else:
 sys.path[:0]=[str(BASE/x) for x in ['masquant-equal-a4-20261203','masquant-train-group64-20261203','masquant-budget-20261202','masquant-stream-infer-20261201']]+[str(ROOT),str(ROOT/'author/masquant')]
 import eval_budget as budget
 import eval_train_contiguous64_128 as control
 import textvqa_by_manifest as formal
 work=HOME.parent/'only18-inputs'/('draw1-seed2-author' if opt.arm=='mas' else 'draw2-seed2-author')
 arm=json.loads((work/'registered.json').read_text())['arms']['author']
 for k in ('scales','cmc','mapping'):assert budget.sha256(P(arm[k]))==arm[k+'_sha256']
 class Finished(Exception):pass
 def probe(model_path,model,output,limit):
  assert P(model_path)==MODEL and output==out
  run(model)
  raise Finished()
 argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','textvqa','--rank','.2','--fast-decode','--verify','--plan',str(work/'plan.json'),'--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(out),'--gpu-cap-mib','19000']
 try:
  with patch.object(formal,'evaluate_model',probe),patch.object(sys,'argv',argv):budget.main()
 except Finished:pass
 assert (out/'done.json').is_file()


