"""Launch a NEW process to validate native/shared/split separately; no active job edits."""
import os,sys,runpy,json
from pathlib import Path
import torch
ROOT=Path(os.environ.get('MAS_ROOT',str(Path.home()/'masquant-repro'))).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/'author/masquant')]
from decode_fast import install,validate
import main

def evaluate(llm,args,logger):
 model=llm.model.cuda().eval()
 group=os.environ.get('FAST_GROUP','native')
 state=install(model,group,ROOT/'results/w4a4-clip-20261201/calibration.json');state['group']=group
 data=torch.load(ROOT/'author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache',map_location='cpu',weights_only=False)
 selected=[e for e in data if 'pixel_values' in e][:2]
 output=Path(os.environ['FAST_OUTPUT']).resolve()
 result=validate(model,state,selected,output)
 print(json.dumps(result,indent=2),flush=True)
 # Validation-only process always ends. Future integration may reuse passed state.
 if not result['passed']:raise RuntimeError('Decode fast validation failed; fallback retained')
main.evaluate=evaluate
os.environ['inference_mode']='split_scales'
model=ROOT/'models/Qwen2.5-VL-3B-Instruct';work=ROOT/'results/w4a4-work'
scales=next((work/'training').rglob('mas_parameters.pth'))
sys.argv=['infer_mas.py','--model',str(model),'--net','qwen2.5-vl-3b','--mode','infer','--wbits','4','--abits','4','--quantize','--LR','--rank','.2','--quant_cmc','0','--scales_path',str(scales),'--save_low_rank_adapters',str(work/'cmc-rank02.pt'),'--output_dir',str(Path(os.environ['FAST_OUTPUT']).resolve().parent/'author-loader')]
os.chdir(ROOT/'author/masquant');runpy.run_path(str(ROOT/'author/masquant/infer_mas.py'),run_name='__main__')
