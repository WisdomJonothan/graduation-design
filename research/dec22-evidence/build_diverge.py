from pathlib import Path as P
proto=P('probe.py').read_text(encoding='utf-8-sig')
new=proto[:proto.index(' results=[];start=')]
new+="""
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
"""
new+=proto[proto.index("\nif opt.arm in ('bf','split','splitbf'):"):]
compile(new,'diverge.py','exec')
P('diverge.py').write_text(new,encoding='utf8')
q=P('scan_queue.py').read_text(encoding='utf-8-sig')
q=q.replace("out=P('scan22')","out=P('diverge22')").replace("key.split('-')[0]+'_probe.py'","'diverge.py'").replace("scan-worker","diverge-worker")
q=q[:q.index('def jobs():')]+"""def jobs():
 for arm in ('bf','mas','splitbf','split'):yield arm,arm,-1
"""+q[q.index('def free()'):]
q=q.replace("if P('STOP').exists():break","if P('STOP').exists():break\n if not any(P('scan22',f'small-L{i}','done.json').exists() for i in [0,20,35]):time.sleep(20);continue")
compile(q,'diverge_queue.py','exec')
P('diverge_queue.py').write_text(q,encoding='utf8')
