import sys,os,json,hashlib,runpy,importlib,types
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'author/masquant'))
MODE=os.environ['RANGE_GRAD_MODE']
OUT=ROOT/f'results/a4-short32-{MODE}-20261118'
OUT.mkdir(exist_ok=False)
class Finished(Exception):pass
rows=[]
checkpoint=next((ROOT/'results/w4a4-work/training').rglob('mas_parameters.pth'))
saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
def install(block):
 if MODE=='detached':
  q=block.self_attn.o_proj.act_quantizer;original=q.fake_quant
  def detached(self,x,scale,zero):return original(x,scale.detach(),zero.detach() if zero is not None else None)
  q.fake_quant=types.MethodType(detached,q)
def after_step(block,loss,epoch,j):
 if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
 for n,p in block.named_parameters():
  if not torch.isfinite(p).all():raise FloatingPointError('Nonfinite parameter '+n)
 rows.append({'step':len(rows)+1,'epoch':epoch,'sample':j,'loss_before_step':float(loss.detach()),'scale1430':float(block.self_attn.o_proj.vision_smooth_scale[1430].detach())})
 (OUT/'training.json').write_text(json.dumps(rows,indent=2))
 print('SHORT_TRAIN',MODE,rows[-1],flush=True)
 if len(rows)==32:
  from quantize.utils import mas_state_dict
  state=mas_state_dict(block)
  saved[1]={k:v.detach().cpu() for k,v in state.items()}
  torch.save(saved,OUT/'mas_parameters.pth')
  (OUT/'completed.json').write_text(json.dumps({'optimizer_steps':32,'updated_block':1,'saved_sha256':hashlib.sha256((OUT/'mas_parameters.pth').read_bytes()).hexdigest()},indent=2))
  raise Finished()
mod=importlib.import_module('quantize.masquant');src=Path(mod.__file__).read_text()
src=src.replace('            reuse_scale(qlayer, args)','            pass # fixed saved checkpoint: no resume scale reset')
src=src.replace('            max_epochs = args.epochs','            if i == 1: install(qlayer)\n            max_epochs = 2 if i == 1 else 0')
src=src.replace('                for j in range(args.nsamples//args.batch_size):','                for j in range(16):')
needle='                    norm = loss_scaler(loss, optimizer, parameters= get_mas_parameters(qlayer, use_shift))'
assert needle in src
src=src.replace(needle,needle+'\n                    after_step(qlayer, loss, epoch, j)')
mod.__dict__.update(install=install,after_step=after_step)
exec(compile(src,str(OUT/'instrumented_training.py'),'exec'),mod.__dict__)
(OUT/'instrumented_training.py').write_text(src)
(OUT/'manifest.json').write_text(json.dumps({'mode':MODE,'scope':'diagnostic short calibration, originalA4 saved start; update block1 all author LET parameters only;32steps,first16 samples twice; other35 blocks original saved values; not full author baseline retraining','seed':2,'lr':0.05,'base_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'gradient_change':'only block1 o_proj activation dynamic range detached' if MODE=='detached' else 'author gradient','args':sys.argv[1:]},indent=2))
try:runpy.run_path(str(ROOT/'author/masquant/main.py'),run_name='__main__')
except Finished:print('SHORT_TRAIN_COMPLETE',MODE,flush=True)
