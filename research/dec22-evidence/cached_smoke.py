"""Exercise the cached probe's exact processor against tiny untrained CPU logits."""
from pathlib import Path as P
import ast,torch
from transformers import GPT2Config,GPT2LMHeadModel
from tokenizers import Tokenizer
torch.manual_seed(37)
torch.set_num_threads(2)
tok=Tokenizer.from_file('/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct/tokenizer.json')
eos=(151645,151643)
tree=ast.parse(P('cached_probe.py').read_text(encoding='utf-8-sig'))
pick=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in ('text','prefix_evidence')]
exec(compile(ast.Module(body=pick,type_ignores=[]),'test','exec'))
model=GPT2LMHeadModel(GPT2Config(vocab_size=151648,n_positions=20,n_embd=16,n_layer=1,n_head=1,eos_token_id=list(eos),pad_token_id=eos[-1])).eval()
with torch.no_grad():
    b=dict(input_ids=torch.tensor([[8,9,10]]),attention_mask=torch.ones(1,3,dtype=torch.long))
    goal=[14,16,151645]
    m=prefix_evidence(b,goal)
    assert len(m)==3
    assert [r['part'] for r in m]==['start','middle','end']
    assert all(r['picked']!=t for r,t in zip(m,goal))
    for j in range(3):
        ids=torch.tensor([[8,9,10]+goal[:j]])
        raw=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,-1]
        assert raw.argmax().item()==m[j]['picked']
    print('PASS: cached logits measured before forcing, exact input prefix, natural stop included')
