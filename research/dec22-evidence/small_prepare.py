from pathlib import Path as P
import torch,json,hashlib
from PIL import Image
from transformers import AutoProcessor
from collections import Counter
torch.set_num_threads(3)
model='/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct'
processor=AutoProcessor.from_pretrained(model,local_files_only=True,use_fast=False,min_pixels=3136,max_pixels=168*112)
root=P('synthetic')
dev=[r for r in json.loads((root/'manifest.json').read_text()) if r['split']=='dev']
assert len(dev)==64 and len(set(r['id'] for r in dev))==64
classes=sorted(set(r['task'] for r in dev))
parts=[[r for r in dev if r['task']==k] for k in classes]
assert len(parts)==4 and all(len(p)==16 for p in parts)
dev=[r for a in zip(*parts) for r in a]
cache=P('small');cache.mkdir(exist_ok=True)
for r in dev:
 msg=[dict(role='system',content='You are a helpful assistant.'),dict(role='user',content=[dict(type='image'),dict(type='text',text=r['question'])])]
 prompt=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
 ids=[processor.tokenizer.encode(r[k],add_special_tokens=False) for k in 'ab']
 assert len(ids[0])==len(ids[1])
 diff=[j for j,(a,b) in enumerate(zip(*ids)) if a!=b];assert len(diff)==1
 r.update(ids=ids,changed=diff[0],inputs={})
 batch={}
 for k in 'abc':
  image=Image.open(root/r['image_'+k]).convert('RGB')
  x=processor(text=[prompt],images=[image],return_tensors='pt',padding=True)
  b={n:x[n].contiguous() for n in ['input_ids','attention_mask','pixel_values','image_grid_thw']}
  assert (b['input_ids']==151655).sum()==b['pixel_values'].shape[0]//4
  assert torch.isfinite(b['pixel_values']).all()
  assert (b['input_ids']==151655).sum()==24
  batch[k]=b
  r['inputs'][k]=hashlib.sha256(b''.join(t.numpy().tobytes() for t in b.values())).hexdigest()
 assert len(set(r['inputs'].values()))==3
 for k in 'bc':
  for n in ['input_ids','attention_mask','image_grid_thw']:assert torch.equal(batch['a'][n],batch[k][n])
 torch.save(batch,cache/(r['id']+'.pt'))
tmp=cache/'prepared.tmp';tmp.write_text(json.dumps(dev,indent=2));tmp.replace(cache/'dev.json')
print('ready',len(dev),Counter(r['task'] for r in dev),flush=True)
