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

