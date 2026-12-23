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
 if opt.layer>=0:
  from restore import replace_one
  replace_one(model,opt.layer,MODEL)
 started=time.time()
 assert opt.layer==-1 and opt.arm in ('bf','splitbf','mas','mas2','split')
 ref='splitbf' if opt.arm.startswith('split') else 'bf'
 eos=tuple(json.loads((MODEL/'generation_config.json').read_text())['eos_token_id'])
 assert set(eos)=={151643,151645}
 def records(p):return [json.loads(z) for z in p.read_text().splitlines()]
 if opt.arm in ('bf','splitbf','mas','mas2','split'):
  assert (HOME/'prefix22'/ref/'done.json').is_file()
  teacher={(r['case'],r['id'],r['side']):r for r in records(HOME/'prefix22'/ref/'positions.jsonl')}
  assert len(teacher)==288
 def text(ids):return tok.decode(ids,skip_special_tokens=True).strip()
 def prefix_evidence(b,ids):
  # Greedy choice is measured on the original raw logits. The processor
  # returns a *new* mask to advance to the next exact teacher prefix.
  from transformers import LogitsProcessor,LogitsProcessorList
  t=b['input_ids'].new_tensor(ids)
  promptlen=b['input_ids'].shape[1]
  class Advance(LogitsProcessor):
   def __call__(self,input_ids,scores):
    j=input_ids.shape[1]-promptlen
    assert 0<=j<len(ids) and scores.shape[0]==1
    choice=torch.full_like(scores,-torch.inf)
    choice[0,ids[j]]=0.
    return choice
  pack=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=len(ids),use_cache=True,
      repetition_penalty=1.,temperature=None,top_k=None,top_p=None,
      logits_processor=LogitsProcessorList([Advance()]),output_logits=True,return_dict_in_generate=True)
  assert pack.sequences[0,promptlen:].tolist()==ids
  logits=torch.cat(pack.logits,dim=0).float()
  assert logits.shape[0]==len(ids) and bool(torch.isfinite(logits).all())
  stop=logits[:,list(eos)].amax(dim=1)
  pred=logits.argmax(-1)
  target=logits.gather(1,t[:,None]).flatten()
  target_lp=target-torch.logsumexp(logits,dim=-1)
  logits[:,list(eos)]=-torch.inf
  choices,ix=logits.topk(2,dim=-1)
  gap=stop-choices[:,0]
  rival=torch.where(ix[:,0]==t,choices[:,1],choices[:,0])
  wordgap=target-rival
  ans=[]
  for j,(chosen,word,a,c,lp) in enumerate(zip(pred.tolist(),ix[:,0].tolist(),gap.tolist(),wordgap.tolist(),target_lp.tolist())):
   goal=ids[j]
   eq=(goal not in eos and bool(text([goal])) and '�' not in text([goal]) and text([goal]).casefold()==text([word]).casefold())
   pos='end' if goal in eos else 'start' if j==0 else 'middle'
   ans.append(dict(top_tie=(a==0 or (a<0 and choices[j,0].item()==choices[j,1].item())),picked_same_visible=(bool(text([goal])) and '\ufffd' not in text([goal]) and text([goal]).casefold()==text([chosen]).casefold()),part=pos,picked=chosen,best_word=word,stop_gap=a,word_gap=c if goal not in eos else None,
                   logp=lp,word_same_visible=eq))
  return ans
 n=0
 for case in ('pilot32','small','real'):
  plan=json.loads((HOME/case/'dev.json').read_text())
  assert len(plan)==(32 if case=='pilot32' else 64)
  for entry in plan:
   key=entry['id']
   pack=torch.load(HOME/case/(key+'.pt'),map_location='cpu',weights_only=True)
   for k in ('x' if case=='pilot32' else 'ab'):
    batch=pack if k=='x' else pack[k]
    check=digest(batch)
    assert check==(entry['digest'] if k=='x' else entry['inputs'][k])
    b={name:value.cuda() for name,value in batch.items()}
    length=b['input_ids'].shape[-1]
    limit=16 if case=='small' else 32
    src=teacher[case,key,k]
    assert (src['digest'],src['ref'])==(check,ref)
    ids=src['ids']
    assert 0<len(ids)<=limit and not set(ids[:-1]).intersection(eos)
    assert ids[-1] in eos or len(ids)==limit
    metrics=prefix_evidence(b,ids)
    item=dict(mode='cached',case=case,id=key,side=k,digest=check,ref=ref,ids=ids,text=text(ids),natural_end=ids[-1] in eos,steps=metrics)
    with (out/'positions.jsonl').open('a') as f:f.write(json.dumps(item,allow_nan=False)+chr(10))
    n+=1
    if n%32==0:print('checked',case,n,flush=True)
 assert n==288
 atom('done.json',dict(arm=opt.arm,ref=ref,n=n,seconds=time.time()-started,peak_GiB=torch.cuda.max_memory_allocated()/2**30))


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


