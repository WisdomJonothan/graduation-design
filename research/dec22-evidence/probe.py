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
 results=[];start=time.time()
 for i,r in enumerate(rows):
  batches=torch.load(HOME/'cache'/(r['id']+'.pt'),map_location='cpu',weights_only=True)
  labels=r['ids']
  assert [tok.decode(a) for a in labels]==[r['a'],r['b']]
  result=dict(id=r['id'],task=r['task'],inputs=r['inputs'])
  j=r['changed']
  for k in 'abc':
   b=batches[k]
   assert digest(b)==r['inputs'][k]
   b={name:v.cuda() for name,v in b.items()}
   length=b['input_ids'].shape[1]
   gen=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=16,use_cache=True,repetition_penalty=1.,temperature=None,top_k=None,top_p=None)
   answer=tok.decode(gen[0,length:].tolist(),skip_special_tokens=True).strip()
   result['pred_'+k]=answer
   result['ok_'+k]=answer==r['b' if k=='b' else 'a']
   scores=[]
   for q,ids in enumerate(labels):
    t=b['input_ids'].new_tensor(ids)
    inp=dict(b,input_ids=torch.cat([b['input_ids'],t[None,:-1]],1),attention_mask=torch.cat([b['attention_mask'],b['attention_mask'].new_ones(1,len(ids)-1)],1))
    logits=model(**inp,use_cache=False).logits[0,-len(ids):].float()
    assert logits.shape[0]==len(ids) and torch.isfinite(logits).all()
    if not q:
     result['m_'+k]=float(logits[j,labels[0][j]]-logits[j,labels[1][j]])
    scores.append(float(logits.log_softmax(-1).gather(-1,t[:,None]).mean()))
    del logits
   result['d_'+k]=scores[0]-scores[1]
  result.update(pair=result['ok_a'] and result['ok_b'],flip=result['pred_a']!=result['pred_c'],sign=result['d_a']>0>result['d_b'],D=result['d_a']-result['d_b'],noise=abs(result['d_a']-result['d_c']),digit_D=result['m_a']-result['m_b'])
  results.append(result)
  with (out/'rows.jsonl').open('a') as f:f.write(json.dumps(result,allow_nan=False)+'\n')
  if i==7:
   atom('smoke.json',stats(results))
   if opt.arm in ('bf','splitbf') and sum(x['pair'] for x in results)<5:
    raise RuntimeError('inspect BF16 prompt and answer formatting before continuing')
  if (i+1)%8==0:print(opt.arm,i+1,stats(results),flush=True)
 atom('done.json',dict(arm=opt.arm,layer=opt.layer,seconds=time.time()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30,torch=torch.__version__,all=stats(results),tasks={t:stats([a for a in results if a['task']==t]) for t in sorted(set(x['task'] for x in results))}))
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


