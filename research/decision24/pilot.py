from pathlib import Path
import json,sys,random,torch
from PIL import Image,ImageFilter
ROOT=Path('/homeC/wujiaheng/masquant-repro')
MODEL=ROOT/'models/Qwen2.5-VL-3B-Instruct'
D=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'author/masquant'))
torch.manual_seed(2)
def prep():
 from transformers import AutoProcessor
 p=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True,use_fast=False)
 imgs=sorted((ROOT/'data/calibration/coco/train2017').glob('*.jpg'))
 random.Random(24).shuffle(imgs)
 assert len(imgs)>=64
 data=[]
 for i,f in enumerate(imgs[:64]):
  x=Image.open(f).convert('RGB')
  x.thumbnail((448,448))
  prompt=['What is the main object in the image?','What color is the main object?','What is happening in the picture?','Where is this scene?'][i%4]+' Answer with a single word.'
  text=p.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=prompt)])],add_generation_prompt=True,tokenize=False)
  pair=[]
  for im in (x,x.filter(ImageFilter.GaussianBlur(10))):
   b=p(text=[text],images=[im],return_tensors='pt')
   pair.append({k:b[k] for k in ('input_ids','attention_mask','pixel_values','image_grid_thw')})
  assert torch.equal(pair[0]['input_ids'],pair[1]['input_ids'])
  data.append((f.name,pair))
 torch.save(data,'pairs.pt')
 print('prepared',len(data))
@torch.inference_mode()
def collect(model,mode,threshold=None,counts=None):
 model.eval()
 data=torch.load(D/'pairs.pt',map_location='cpu',weights_only=True)
 for t in ([None] if mode=='bf' else [1.,0.,.05,.10,.20]):
  if threshold is not None:threshold[0]=t
  rows=[]
  for name,pair in data:
   for b in pair:
    y=model(**{k:v.cuda() for k,v in b.items()},use_cache=False,return_dict=True).logits[0,-1].float().cpu()
    assert torch.isfinite(y).all()
    rows.append(y)
  if counts is not None:assert counts==[len(rows)]*252;counts[:]=[0]*252
  torch.save(torch.stack(rows).reshape(len(data),2,-1),D/(mode+str(t)+'.pt'))
  print('completed',mode,t)
def score():
 def load(k):return torch.load(k+'.pt',weights_only=True,map_location='cpu')
 f=load('bfNone')
 ref=load('q1.0')
 def objective(x):
  # Keep the same two competitors for every candidate, from the teacher and baseline.
  top=f[:,0].argmax(-1)
  def rival(v):
   return v[:,0].scatter(1,top[:,None],-torch.inf).argmax(-1)
  a,b=rival(f),rival(ref)
  def gap(v,c):
   i=torch.arange(len(v))
   return v[i,:,top]-v[i,:,c]
  def loss(c):
   u,v=gap(f,c),gap(x,c)
   anchor=torch.nn.functional.smooth_l1_loss(v[:,0],u[:,0],reduction='none')
   delta=lambda z:z[:,0]-z[:,1]
   visual=torch.nn.functional.smooth_l1_loss(delta(v),delta(u),reduction='none')
   return torch.stack([anchor,anchor+0.5*visual],1)
  values=(loss(a)+loss(b))/2
  kl=torch.nn.functional.kl_div(x[:,0].log_softmax(-1),f[:,0].softmax(-1),reduction='none').sum(-1)
  return torch.cat([values,kl[:,None],(x[:,0].argmax(-1)==top).float()[:,None]],1)
 results={}
 for t in [1.,.1,0.,.05,.2]:
  z=objective(load('q'+str(t)))
  assert torch.isfinite(z).all()
  results[t]=dict(cal=z[:32].mean(0).tolist(),holdout=z[32:].mean(0).tolist())
 best={name:min(results,key=lambda t:results[t]['cal'][j]) for j,name in enumerate(['margin','margin_visual','KL'])}
 Path('pilot-results.json').write_text(json.dumps(dict(selected=best,columns=['margin','margin_visual','KL','teacher_agreement'],results=results),indent=2))
 print(best)
if __name__=='__main__':
 if sys.argv[1]=='prep':prep()
 if sys.argv[1]=='bf':
  from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration as Q
  collect(Q.from_pretrained(str(MODEL),torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',local_files_only=True).cuda(),'bf')
 if sys.argv[1]=='score':score()
