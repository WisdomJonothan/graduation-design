from pathlib import Path as P
import json,io,hashlib,random,torch
from collections import Counter
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoProcessor
torch.set_num_threads(3)
root=P('/homeC/wujiaheng/masquant-repro')
model=str(root/'models/Qwen2.5-VL-3B-Instruct')
proc=AutoProcessor.from_pretrained(model,use_fast=False,local_files_only=True)
cache=P('real_next');cache.mkdir(exist_ok=True)
assert not (cache/'dev.json').exists()
def norm(s):return ' '.join(s.lower().split())
pairs=json.loads(P('../universal21.json').read_text())['pairs']
qs={q for p in pairs for q in p['ids']}
records={}
for f in sorted((root/'data/textvqa-val').glob('validation-*.parquet')):
 for batch in pq.ParquetFile(f).iter_batches(batch_size=48,columns=['question_id','question','image_id','image','answers']):
  for v in batch.to_pylist():
   if v['question_id'] in qs:records[v['question_id']]=v
assert len(records)==420
eligible=[]
for pair in pairs:
 x,y=[records[q] for q in pair['ids']]
 assert norm(x['question'])==norm(y['question']) and x['image_id']!=y['image_id']
 refs=[Counter(norm(a) for a in z['answers']) for z in (x,y)]
 ab=[z.most_common(1)[0] for z in refs]
 if min(n for a,n in ab)<3 or set(refs[0])&set(refs[1]):continue
 if any(a in ('','unknown','n/a','unanswerable','no answer') for a,n in ab):continue
 ids=[proc.tokenizer.encode(a,add_special_tokens=False) for a,n in ab]
 if max(map(len,ids))>8:continue
 eligible.append(dict(id='vqa-'+str(pair['ids'][0]),split='real',task='natural',question=norm(x['question']),qids=pair['ids'],a=ab[0][0],b=ab[1][0],ids=ids,inputs={},accepted=[[w for w,n in z.items() if n>=3] for z in refs]))
print('eligible',len(eligible),flush=True)
assert len(eligible)>=64
random.Random(221226).shuffle(eligible)
old=json.loads(P('real/dev.json').read_text())
assert len(eligible)==192 and [r['qids'] for r in old]==[r['qids'] for r in eligible[:64]]
dev=eligible[64:]
assert len(dev)==128
assert len({q for r in old+dev for q in r['qids']})==384
assert len({records[q]['image_id'] for r in old+dev for q in r['qids']})==384
assert len({r['question'] for r in old+dev})==192
def pixel(t):return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
seen=set()
for r in old:
 z=torch.load(P('real',r['id']+'.pt'),weights_only=True,map_location='cpu')
 seen.update(pixel(z[k]['pixel_values']) for k in 'ab')
print('prior distinct pixel tensors',len(seen),flush=True)
assert len(seen)==128
for i,r in enumerate(dev):
 msg=[dict(role='system',content='You are a helpful assistant.'),dict(role='user',content=[dict(type='image'),dict(type='text',text=r['question']+' Answer with a single word or short phrase.')])]
 prompt=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
 data={}
 for k,q in zip('ab',r['qids']):
  img=Image.open(io.BytesIO(records[q]['image']['bytes'])).convert('RGB')
  x=proc(text=[prompt],images=[img],return_tensors='pt',padding=True)
  b={n:x[n].contiguous() for n in ['input_ids','attention_mask','pixel_values','image_grid_thw']}
  assert (b['input_ids']==151655).sum()==b['pixel_values'].shape[0]//4
  assert torch.isfinite(b['pixel_values']).all()
  px=pixel(b['pixel_values'])
  assert px not in seen
  seen.add(px)
  r.setdefault('pixels',{})[k]=px
  data[k]=b
  r['inputs'][k]=hashlib.sha256(b''.join(t.numpy().tobytes() for t in b.values())).hexdigest()
 assert r['inputs']['a']!=r['inputs']['b']
 torch.save(data,cache/(r['id']+'.pt'))
 if (i+1)%16==0:print(i+1,flush=True)
tmp=cache/'prepared.tmp';tmp.write_text(json.dumps(dev,indent=2));tmp.replace(cache/'dev.json')
