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
 # An exploratory comparison on the same 20 fixed errors for all five checkpoints.
 if case=='small':
  def encode(s):return tok.encode(s,add_special_tokens=False).ids
  end=encode('<|im_end|>\n<|im_start|>assistant\n')
  fixtures=json.loads((P(__file__).parent/'foils.json').read_text())
  assert len(fixtures)==20
  plans={c:{r['id']:r for r in json.loads((HOME/c/'dev.json').read_text())} for c in ('small','real')}
  for z in fixtures:
   c=z['case'];r=plans[c][z['id']];key=r['id'];side=z['side']
   question=r['question'].split(' Reply with ')[0] if c=='small' else r['question']
   orig=torch.load(HOME/c/(key+'.pt'),map_location='cpu',weights_only=True)[side]
   assert digest(orig)==r['inputs'][side]
   b={k:v.cuda() for k,v in orig.items()};ids=orig['input_ids'][0].tolist()
   assert ids[-len(end):]==end and ids.count(151653)==1
   pos=ids.index(151653)+1
   log=dict(**z,results={})
   assert z['goal']==r[side]
   for mode,foil in [('original',r['b' if side=='a' else 'a']),('error',z['foil'])]:
    hits=[]
    for target in ['A','B']:
     a,d=(r[side],foil) if target=='A' else (foil,r[side])
     prompt=question+'\nA. '+a+'\nB. '+d+'\nAnswer with only the letter A or B.'
     x=b['input_ids'].new_tensor([ids[:pos]+encode(prompt)+end])
     args=dict(b,input_ids=x,attention_mask=torch.ones_like(x))
     res=model.generate(**args,do_sample=False,num_beams=1,max_new_tokens=1,use_cache=True,repetition_penalty=1.,temperature=None,top_k=None,top_p=None,return_dict_in_generate=True,output_logits=True)
     scores=res.logits[0][0].float();assert torch.isfinite(scores).all()
     pred=tok.decode([int(res.sequences[0,-1])],skip_special_tokens=False).strip()
     hit=dict(pred=pred,goal=target,correct=pred==target,gap=float(scores[encode('A')[0]]-scores[encode('B')[0]])*(1 if target=='A' else -1))
     hits.append(hit)
    log['results'][mode]=hits
   with (out/'hard.jsonl').open('a') as f:f.write(json.dumps(log,allow_nan=False)+'\n')
  atom('hard_done.json',dict(arm=opt.arm,n=len(fixtures),seconds=time.time()-start))
 n=0;disagree=0
 for r in entries:
  key=r['id'];pack=torch.load(HOME/case/(key+'.pt'),map_location='cpu',weights_only=True)
  for side in 'ab':
   orig=pack[side];assert digest(orig)==r['inputs'][side]
   b={k:v.cuda() for k,v in orig.items()}
   prefix=b['input_ids'].shape[1];cap=16 if case=='small' else 32
   correct=r['ids'][int(side=='b')]
   distractor=r['ids'][int(side=='a')]
   assert correct and distractor and correct!=distractor and decode(correct)==r[side]
   assert not set(correct+distractor).intersection(eos)
   def trajectory(target=None):
    class Force(LogitsProcessor):
     def __call__(self,input_ids,scores):
      j=input_ids.shape[1]-prefix
      new_scores=torch.full_like(scores,-torch.inf)
      new_scores[0,target[j]]=0.
      return new_scores
    extra={} if target is None else dict(logits_processor=LogitsProcessorList([Force()]))
    res=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=cap if target is None else len(target),use_cache=True,repetition_penalty=1.,temperature=None,top_k=None,top_p=None,return_dict_in_generate=True,output_logits=True,**extra)
    ids=res.sequences[0,prefix:].tolist()
    if target is not None:assert ids==target
    scores=torch.cat(res.logits,dim=0).float()
    assert len(ids)==scores.shape[0] and torch.isfinite(scores).all()
    chosen=scores.argmax(1).tolist()
    if target is None:assert chosen==ids
    labels=b['input_ids'].new_tensor(ids)
    val=scores.gather(1,labels[:,None]).squeeze(1)
    lp=(val-torch.logsumexp(scores,dim=1)).tolist()
    rank=1+(scores>val[:,None]).sum(1)
    margin=val-scores.max(1).values
    ties=(scores==val[:,None]).sum(1)
    ends=scores[:,list(eos)].logsumexp(1)-scores.logsumexp(1)
    best=scores.topk(3,dim=-1).indices.tolist()
    # Joint stop mass of both accepted EOS tokens, conditional on the same prefix.
    ended=ids[-1] in eos
    k=len(ids)-int(ended)
    return dict(text=decode(ids),ids=ids,greedy=chosen,top3=best,rank=rank.tolist(),margin=margin.tolist(),ties=ties.tolist(),logp=lp,
       ended=ended,words=k,mean_no_stop=mean(lp[:k]) if k else None,sum_no_stop=sum(lp[:k]),stop_lp=float(ends[-1]) if ended else None,
       mean_with_stop=(sum(lp[:k])+float(ends[-1]))/(k+1) if ended else None,
       sum_with_stop=sum(lp[:k])+float(ends[-1]) if ended else None)
   free=trajectory()
   def force(ids):
    if free['ids']==ids+[stop]:return free
    return trajectory(ids+[stop])
   yes=force(correct);no=force(distractor)
   def diff(x,y):
    return next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
   j=diff(correct+[stop],distractor+[stop])
   assert j<=min(len(correct),len(distractor))
   assert yes['greedy'][:j+1]==no['greedy'][:j+1]
   first=diff(yes['ids'],free['ids'])
   agreement=yes['greedy'][:first+1]==free['ids'][:first+1]
   disagree+=int(not agreement)
   if not agreement:raise RuntimeError('cached replay mismatch at first divergence '+key+' '+side)
   ok=(free['text']==r[side] if case=='small' else norm(free['text']) in r['accepted'][int(side=='b')])
   altok=(norm(free['text'])==norm(r[side]))
   item=dict(id=key,side=side,case=case,source=r['inputs'][side],accepted=ok,canonical=altok,
     candidate_first=j,free_first=first,first_match=agreement,free=free,yes=yes,no=no)
   with (out/'rows.jsonl').open('a') as f:f.write(json.dumps(item,allow_nan=False)+'\n')
   n+=1
   if n%16==0:print(case,n,'divergences mismatched',disagree,flush=True)
   if n==16:atom('smoke.json',dict(n=n,mismatches=disagree))
 assert n==len(entries)*2
 atom('done.json',dict(arm=opt.arm,case=case,n=n,mismatches=disagree,seconds=time.time()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30))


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


