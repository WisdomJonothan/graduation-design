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
 import re
 start=time.time()
 def encode(s):return tok.encode(s,add_special_tokens=False).ids
 def dec(ids):return tok.decode(ids,skip_special_tokens=False)
 end=encode('<|im_end|>\n<|im_start|>assistant\n')
 assert len(encode('A'))==len(encode('B'))==1
 ai,bi=encode('A')[0],encode('B')[0]
 case=opt.case
 entries=json.loads((HOME/case/'dev.json').read_text())
 assert len(entries)==(128 if case=='real_next' else 64)
 n=0;good=0;bad=0;consistent=0
 for r in entries:
  key=r['id'];pack=torch.load(HOME/case/(key+'.pt'),map_location='cpu',weights_only=True)
  question=r['question'].split(' Reply with ')[0] if case=='small' else r['question']
  for side in 'ab':
   orig=pack[side];assert digest(orig)==r['inputs'][side]
   b={k:v.cuda() for k,v in orig.items()}
   ids=orig['input_ids'][0].tolist()
   assert ids[-len(end):]==end and ids.count(151653)==1
   pos=ids.index(151653)+1
   prev=dec(ids[pos:-len(end)])
   assert prev.startswith(question) and r['a']!=r['b'],(key,prev,question)
   results=[]
   for order in ('ab','ba'):
    prompt=question+'\nA. '+r[order[0]]+'\nB. '+r[order[1]]+'\nAnswer with only the letter A or B.'
    updated=ids[:pos]+encode(prompt)+end
    assert updated.count(151655)==ids.count(151655)
    x=b['input_ids'].new_tensor([updated])
    args=dict(b,input_ids=x,attention_mask=torch.ones_like(x))
    res=model.generate(**args,do_sample=False,num_beams=1,max_new_tokens=1,use_cache=True,repetition_penalty=1.,temperature=None,top_k=None,top_p=None,return_dict_in_generate=True,output_logits=True)
    scores=res.logits[0][0].float()
    assert torch.isfinite(scores).all()
    pred=int(res.sequences[0,-1])
    assert pred==int(scores.argmax())
    answer=dec([pred]).strip()
    target='AB'[order.index(side)]
    gap=float(scores[ai]-scores[bi])*(1 if target=='A' else -1)
    ok=target==answer
    results.append(dict(order=order,pred=dec([pred]),goal=target,valid=answer in ('A','B'),correct=ok,ab_gap=gap))
    good+=ok;bad+=int(answer not in ('A','B'))
   n+=1;consistent+=int(all(x['correct'] for x in results))
   item=dict(id=key,side=side,case=case,both=all(x['correct'] for x in results),results=results,source=r['inputs'][side])
   with (out/'rows.jsonl').open('a') as f:f.write(json.dumps(item,allow_nan=False)+'\n')
   if n%16==0:print(case,n,consistent,bad,flush=True)
   if n==16:atom('smoke.json',dict(n=n,both=consistent,invalid=bad))
 assert n==len(entries)*2
 atom('done.json',dict(arm=opt.arm,case=case,n=n,both=consistent,correct=good,invalid=bad,seconds=time.time()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30))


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


