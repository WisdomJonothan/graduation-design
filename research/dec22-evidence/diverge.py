from pathlib import Path as P
import os,sys,json,hashlib,time,argparse
from statistics import mean
from unittest.mock import patch
import torch
ROOT=P('/homeC/wujiaheng/masquant-repro')
MODEL=ROOT/'models/Qwen2.5-VL-3B-Instruct'
BASE=P('/homeB/wujiaheng')
HOME=P(__file__).resolve().parent
os.chdir(HOME)
ap=argparse.ArgumentParser()
ap.add_argument('arm',choices=['bf','mas','split','mas2','splitbf'])
ap.add_argument('output',type=P)
ap.add_argument('--layer',type=int,default=-1)
opt=ap.parse_args()
out=opt.output.resolve()
rows=json.loads(P('cache/dev.json').read_text())
assert len(rows)==64 and all(r['split']=='dev' for r in rows)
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
 return dict(n=len(items),pair=rate('pair'),a=rate('ok_a'),b=rate('ok_b'),c=rate('ok_c'),background_flip=rate('flip'),sign=rate('sign'),D=mean(r['D'] for r in items),noise=mean(r['noise'] for r in items))
@torch.inference_mode()
def run(model):
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
 model.eval()
 if opt.layer>=0:
  from restore import replace_one
  replace_one(model,opt.layer,MODEL)

 started=time.time()
 ref='bf' if opt.arm in ('bf','mas') else 'splitbf'
 quant='mas' if ref=='bf' else 'split'
 n=matched=0
 def original(task,k):
  return {a['id']:a for a in map(json.loads,(HOME/(task+'_runs')/k/'rows.jsonl').read_text().splitlines())}
 for case in ['small','real']:
  m=original(case,quant);f=original(case,ref)
  plan=json.loads((HOME/case/'dev.json').read_text())
  assert len(plan)==len(m)==len(f)==64
  maxlen=16 if case=='small' else 32
  for r in plan:
   i=r['id'];batch=None
   for k in 'ab':
    old=f[i]['pred_'+k];new=m[i]['pred_'+k]
    if old==new:continue
    if batch is None:batch=torch.load(HOME/case/(i+'.pt'),map_location='cpu',weights_only=True)
    assert digest(batch[k])==r['inputs'][k]==f[i]['inputs'][k]==m[i]['inputs'][k]
    b={key:v.cuda() for key,v in batch[k].items()}
    pack=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=maxlen,use_cache=True,repetition_penalty=1.,temperature=None,top_k=None,top_p=None,output_logits=True,return_dict_in_generate=True)
    ids=pack.sequences[0,b['input_ids'].shape[1]:]
    scores=torch.cat(pack.logits,dim=0).float()
    assert len(ids)==len(scores)>0 and torch.isfinite(scores).all()
    answer=tok.decode(ids.tolist(),skip_special_tokens=True).strip()
    ok=answer==(old if opt.arm==ref else new)
    picked=scores.gather(1,ids[:,None])
    gaps,idx=(scores-picked).topk(32,dim=-1)
    values=dict(case=case,id=i,k=k,before=old,after=new,ref_correct=f[i]['ok_'+k],quant_correct=m[i]['ok_'+k],matches=ok,raw_greedy=bool((ids==scores.argmax(-1)).all()),generated=answer,ids=ids.tolist(),top=idx.tolist(),gaps=gaps.tolist())
    with (out/'trace.jsonl').open('a') as stream:stream.write(json.dumps(values,allow_nan=False)+chr(10))
    n+=1;matched+=int(ok)
    if n%8==0:print(n,matched,flush=True)
    del pack,ids,scores,picked,gaps,idx
 assert n>0
 atom('done.json',dict(arm=opt.arm,reference=ref,quant=quant,n=n,identical=matched,seconds=time.time()-started))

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


