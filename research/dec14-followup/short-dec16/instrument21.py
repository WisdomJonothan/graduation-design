from pathlib import Path
for name in ('doc18','ocr18full'):
 p=Path(name+'.py');s=p.read_text()
 if 'metric21' in s:continue
 if not p.with_suffix('.pre21.py').exists():p.with_suffix('.pre21.py').open('x').write(s)
 assert s==p.with_suffix('.pre21.py').read_text()
 def change(a,b):
  global s
  assert s.count(a)==1,a
  s=s.replace(a,b)
 change("assert variant in", """gate21=variant=='ocrgate'
if gate21:variant='ocrboth'
assert variant in""")
 change("        counts=[0]*252", """        counts=[0]*252
        metric21=torch.zeros((n,252,4),device='cuda',dtype=torch.float32)""")
 change("                    picked=candidates.gather", """                    if gate21:
                        choice=torch.where(best<0.9*err[0],choice,0)
                        best=torch.where(choice!=0,best,err[0])
                    metric21[current[0],j]=torch.stack([err[0].sum(),best.sum(),z.float().square().sum(),(choice!=0).sum().float()])
                    picked=candidates.gather""")
 change("        assert counts==[n]*252,counts","""        assert counts==[n]*252,counts
        import numpy as np
        arr=metric21.cpu().numpy()
        assert np.isfinite(arr).all() and (arr[:,:,1]<=arr[:,:,0]).all()
        np.save(out/'error21.npy',arr)
        (out/'error21.json').write_text(json.dumps(dict(gate=gate21,columns=['before','after','energy','changed_groups'],per_question=arr.sum(1,dtype=np.float64).tolist())))""")
 change("result=dict(variant=variant,n=1000,official=r)" if name=='ocr18full' else 'result=dict(variant=a.output.name.split("-")[0],n=n,official=r)', 'result=dict(variant=a.output.name.split("-")[0],n=n,official=r,gate21=gate21)')
 compile(s,str(p),'exec')
 q=p.with_suffix('.stage21');q.open('x').write(s);q.replace(p)
 shell=Path(name+'.sh').read_text().replace('base|scale|rank|both','gate').replace('if enough && sleep 8 && enough;then','if enough && sleep 8 && enough;then')
 Path(name+'gate.sh').open('x').write(shell)
