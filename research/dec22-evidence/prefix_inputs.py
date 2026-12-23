"""Select a fixed label-free COCO pilot before GPU work. Check exact image tensors."""
import os,json,sys,hashlib
from pathlib import Path as P
import torch
here=P(__file__).resolve().parent
os.chdir(here)
sys.path.insert(0,str(here.parent))
from short_inputs import short_inputs
torch.set_num_threads(2)
def read(p):return json.loads(P(p).read_text())
def pix(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
cache=P('pilot32-co256.cache')
names=read('/homeC/wujiaheng/masquant-repro/author/masquant/dataset/sharegpt4v_instruct_gpt4-vision_cap100k_filtered_coco_image.json')
assert len({r['image'] for r in names[:288]})==288
src=read('../../experiment-2-inputs.json')['sources']
exclude=set(src['draw1']['pixel_ids'])|set(src['draw2']['pixel_ids'])
for task in ('real','small'):
    for r in read(task+'/dev.json'):
        batch=torch.load(P(task,r['id']+'.pt'),weights_only=True,map_location='cpu')
        for k in 'ab':exclude.add(pix(batch[k]['pixel_values']))
data=torch.load(cache,weights_only=False,map_location='cpu')
assert len(data)==32
used=set();new=[]
for idx,r in enumerate(data):
    z=pix(r['pixel_values'])
    if z in exclude or z in used:continue
    used.add(z);new.append((idx,z))
print('eligible',len(new),'dtype',data[0]['pixel_values'].dtype,flush=True)
assert len(new)>=32
folder=P('pilot32');folder.mkdir(exist_ok=True)
entries=[]
for j,(idx,z) in enumerate(new[:32]):
    b={n:t.contiguous().clone() for n,t in short_inputs(data[idx],j).items()}
    assert set(b)=={'attention_mask','input_ids','pixel_values','image_grid_thw'}
    assert int((b['input_ids']==151655).sum())==len(b['pixel_values'])//4
    tag='pilot-'+str(j).zfill(2)
    assert torch.isfinite(b['pixel_values']).all()
    item=dict(id=tag,source_index=256+idx,filename=names[256+idx]['image'],question_group=j%4,image=z,
        digest=hashlib.sha256(b''.join(b[n].view(torch.uint8).numpy().tobytes() for n in ('input_ids','attention_mask','pixel_values','image_grid_thw'))).hexdigest())
    temp=folder/(tag+'.tmp')
    torch.save(b,temp);temp.replace(folder/(tag+'.pt'))
    entries.append(item)
p=folder/'dev.tmp';p.write_text(json.dumps(entries,indent=2));p.replace(folder/'dev.json')
print('done',len(entries))
