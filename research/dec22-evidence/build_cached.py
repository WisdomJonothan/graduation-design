"""Reuse exact matched prefixes, changing only the execution path to cached generate."""
from pathlib import Path as P
def get(n):return P(n).read_text(encoding='utf-8-sig')
def emit(n,s):
    compile(s,n,'exec')
    P(n).write_text(s,encoding='utf8')
s=get('prefix_probe.py')
s=s.replace(' if opt.arm!=ref:\n  assert (out.parent/ref/'," if opt.arm in ('bf','splitbf','mas','mas2','split'):\n  assert (HOME/'prefix22'/ref/")
s=s.replace("records(out.parent/ref/","records(HOME/'prefix22'/ref/")
s=s[:s.index('  # Compare both models')]+"""  # Greedy choice is measured on the original raw logits. The processor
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
"""+s[s.index('  assert logits.shape[0]'):]
s=s[:s.index('    if opt.arm==ref:')]+"""    src=teacher[case,key,k]
    assert (src['digest'],src['ref'])==(check,ref)
    ids=src['ids']
"""+s[s.index('    assert 0<len(ids)'):]
s=s.replace("item=dict(case=case","item=dict(mode='cached',case=case").replace("ans.append(dict(part=pos","ans.append(dict(top_tie=(a==0 or (a<0 and choices[j,0].item()==choices[j,1].item())),picked_same_visible=(bool(text([goal])) and '\\ufffd' not in text([goal]) and text([goal]).casefold()==text([chosen]).casefold()),part=pos")
s=s.replace("   goal=ids[j]","   goal=ids[j]")
assert "out.parent/ref" not in s
emit('cached_probe.py',s)
q=get('scan_queue.py').replace("P('scan22')","P('cached22')").replace('scan-worker','cached-worker').replace("key.split('-')[0]+'_probe.py'","'cached_probe.py'")
q=q[:q.index('def jobs():')]+"""def jobs():
 for arm in ('splitbf','bf','split','mas','mas2'):yield arm,arm,-1
def ready():
 base=[P('prefix22',a,'done.json') for a in ('splitbf','bf')]
 if not all(x.exists() for x in base):return False
 if gpu=='0':
  return all(P('retest22',c+'-L27','done.json').exists() or P('retest22',c+'-L27.failed').exists() for c in ['real','small'])
 return all(P('confirm27',arm+'-'+t).exists() or P('confirm27',arm+'-'+t+'.failed').exists() for arm in ['mas','mas2'] for t in ['base','L27'])
"""+q[q.index('def free():'):]
q=q.replace(" if P('STOP').exists():break"," if P('STOP').exists():break\n if not ready():time.sleep(20);continue")
emit('cached_queue.py',q)
