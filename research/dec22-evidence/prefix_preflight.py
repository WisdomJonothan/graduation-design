"""CPU checks of all inputs plus numerical tests of scorer and stop decisions."""
from pathlib import Path as P
import ast,json,torch,types
from tokenizers import Tokenizer
from hashlib import sha256
torch.set_num_threads(2)
tree=ast.parse(P('prefix_probe.py').read_text(encoding='utf-8-sig'))
def fn(name):
 return next(f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name==name)
eos=(151645,151643)
tok=Tokenizer.from_file('/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct/tokenizer.json')
import hashlib
exec(compile(ast.Module(body=[fn(k) for k in ('digest','text','prefix_evidence')],type_ignores=[]),'preflight','exec'))
class TestModel:
 def __call__(self,**kw):
  assert kw['input_ids'].tolist()==[[101,102,16,17]] and kw['attention_mask'].tolist()==[[1,1,1,1]]
  assert not kw['use_cache']
  l=torch.zeros((1,4,151648))
  l[0,1,16]=4;l[0,2,18]=3;l[0,3,151643]=5
  return types.SimpleNamespace(logits=l)
model=TestModel()
b={'input_ids':torch.tensor([[101,102]]),'attention_mask':torch.tensor([[1,1]])}
x=prefix_evidence(b,[16,17,151645])
assert [r['part'] for r in x]==['start','middle','end']
assert [r['stop_gap'] for r in x]==[-4,-3,5]
assert [r['word_gap'] for r in x]==[4,-3,None]
assert [r['picked'] for r in x]==[16,18,151643]
print('fixed-prefix scoring passed')
seen=set()
for case in ('pilot32','small','real'):
 for r in json.loads(P(case,'dev.json').read_text()):
  z=torch.load(P(case,r['id']+'.pt'),map_location='cpu',weights_only=True)
  for k in ('x' if case=='pilot32' else 'ab'):
   a=z if k=='x' else z[k]
   h=digest(a)
   assert h==(r['digest'] if k=='x' else r['inputs'][k])
   assert h not in seen
   seen.add(h)
assert len(seen)==288
print('distinct verified images and prompts',len(seen))
