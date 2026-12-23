from types import SimpleNamespace
from pathlib import Path
import torch,textwrap
from rank_features import setup
from fit_rank17 import fit,evaluate
torch.manual_seed(17)
llm=SimpleNamespace(layers=[torch.nn.Identity() for _ in range(36)],norm=torch.nn.Identity())
model=SimpleNamespace(model=SimpleNamespace(language_model=llm),lm_head=torch.nn.Linear(16,24,bias=False,dtype=torch.bfloat16))
extract=setup(model)
stub=Path('rerank17.py').read_text()
exec(textwrap.dedent(stub[stub.index('    decisions=[]'):stub.index('    until=formal')]))
current=[0];coeff=[1.,0.,0.,0.,0.]
with torch.inference_mode():
 for gap in (.5,2.):
  x=torch.zeros(1,6,16,dtype=torch.bfloat16);x[0,-1,0]=1
  model.lm_head.weight.zero_()
  model.lm_head.weight[0,0]=2;model.lm_head.weight[1,0]=2-gap
  for layer in llm.layers:layer(-x)
  first[0]=True
  y=model.lm_head(x)
  assert y[0,-1].argmax()==int(gap<=1)
  assert model.lm_head(x)[0,-1].argmax()==0
print(decisions)
data=[dict(ids=[0,1],scores=[[0,1]]*5+[[.25,0]],probs=[.1,.9],gold=1)]*10
b=fit(data)
assert evaluate(data,b)['fixed']==10
print('calibration and first-token-only test passed')
