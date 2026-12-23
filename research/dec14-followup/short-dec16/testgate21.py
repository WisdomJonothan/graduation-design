import torch,textwrap
from pathlib import Path
for p in ['doc18.py','ocr18full.py']:
 s=Path(p).read_text()
 snippet=textwrap.dedent(s[s.index('                    best,choice='):s.index('                    y[0,-1].copy_')])
 for gate21 in [False,True]:
  err=torch.tensor([[0.,100.,100.,100.],[0.,91.,90.,89.]])
  current=[0];j=0;metric21=torch.zeros(1,1,4)
  z=torch.zeros(4,64);candidates=torch.stack([z,z+1])
  exec(snippet)
  assert choice.tolist()==([0,0,0,1] if gate21 else [0,1,1,1])
  assert picked[:,0].tolist()==choice.tolist()
  assert metric21[0,0].tolist()==([300,289,0,1] if gate21 else [300,270,0,3])
 print(p,'passed')
