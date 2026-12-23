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
