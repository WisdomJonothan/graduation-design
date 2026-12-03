"""ScienceQA-FULL test entry; CPU unit checks, split/merge, injectable model."""
import argparse,hashlib,io,json,os,shutil,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
DATA=Path('/homeB/wujiaheng/masquant-data/ScienceQA-69dd4d6/scienceqa-test.parquet')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def load(part):
 import pyarrow as pa,pyarrow.parquet as pq
 table=pq.read_table(DATA);assert table.num_rows==4241
 image=table['image'].to_pylist()
 ids=[i for i,x in enumerate(image) if part=='all' or ((x is not None)==(part=='image'))]
 return table.take(pa.array(ids,type=pa.int64())),ids

def cpu_check(output):
 from PIL import Image
 from lmms_eval.tasks.scienceqa import utils
 table,ids=load('all');rows=table.to_pylist();counts={}
 checks=[]
 for kind in ('image','text'):
  row=next(r for r in rows if (r['image'] is not None)==(kind=='image'))
  d=dict(row)
  if d['image'] is not None:d['image']=Image.open(io.BytesIO(d['image']['bytes'])).convert('RGB')
  assert len(utils.sqa_doc_to_visual(d))==(1 if kind=='image' else 0)
  target=utils.sqa_doc_to_target(d)
  for pred,want in ((target,1),(target.lower(),1),(target+'. explanation',1),('The answer is '+target,0),('',0)):
   assert utils.sqa_process_results(d,[pred])['exact_match']==want
  for fmt in ('default','qwen_vl'):
   prompt=utils.sqa_doc_to_text(d,{'format':fmt,'pre_prompt':'','post_prompt':"\nAnswer with the option's letter from the given choices directly."})
   assert d['question'] in prompt and 'A.' in prompt
   checks.append({'kind':kind,'format':fmt,'prompt':prompt,'target':target})
  counts[kind]=len(load(kind)[1])
 assert sum(counts.values())==4241
 Path(output).write_text(json.dumps({'source':str(DATA),'sha256':sha(DATA),'rows':4241,'counts':counts,'prompt_score_checks':checks,'official_yaml_default_max_tokens':16,'study_override_max_tokens':128},indent=2))
 print(counts)

def evaluate_model(model_path,model,output,limit=None,subset=None):
 import inspect,pdb
 import torch,lmms_eval,pyarrow.parquet as pq
 from author_eval import evaluator,TaskManager
 from models import LMMClass as adapter
 output=Path(output);output.mkdir(parents=True,exist_ok=True)
 if (output/'samples.json').exists() or (output/'progress.jsonl').exists():raise FileExistsError('Use a fresh evaluation directory')
 run_id=os.environ['SCIENCEQA_RUN_ID']
 part=subset or os.environ.get('SCIENCEQA_SUBSET','all');table,ids=load(part)
 if limit is not None:table=table.slice(0,limit);ids=ids[:limit]
 source=Path(lmms_eval.__file__).parent/'tasks/scienceqa'
 original=adapter.LMMClass.generate_until
 generate=model.generate
 debugger=pdb.set_trace
 trace={}
 def nonfinite_breakpoint(*args,**kwargs):
  frame=inspect.currentframe().f_back
  hidden=frame.f_locals.get('hidden_states')
  if (Path(frame.f_code.co_filename).name=='modeling_qwen2_5_vl.py' and frame.f_code.co_name=='forward'
      and isinstance(hidden,torch.Tensor) and torch.isnan(hidden).any().item()):
   raise FloatingPointError('NaN in author Qwen2.5-VL decoder input layer normalization')
  raise RuntimeError(f'Unexpected debugger entry in {frame.f_code.co_filename}:{frame.f_lineno}')
 def measured(*args,**kwargs):
  assert kwargs['max_new_tokens']==128 and kwargs['eos_token_id']==151645
  assert kwargs['use_cache'] and not kwargs['do_sample'] and kwargs['num_beams']==1
  tokens=kwargs['input_ids']
  trace['has_input_image']=kwargs.get('pixel_values') is not None
  trace['prompt_length']=int(tokens.shape[1])
  continuation=generate(*args,**kwargs)
  trace['generated_tokens']=int(continuation.shape[1]-tokens.shape[1])
  trace['ended_eos']=bool(continuation[0,-1].item()==kwargs['eos_token_id'])
  return continuation
 def traced(self,requests):
  out=[]
  for request in requests:
   doc_id=int(request.args[3]);trace.clear()
   failure=None
   try:
    prediction,=original(self,[request])
   except (FloatingPointError,torch.OutOfMemoryError) as exc:
    failure={'type':type(exc).__name__,'detail':str(exc).splitlines()[0]}
    prediction=''
    if isinstance(exc,torch.OutOfMemoryError):torch.cuda.empty_cache()
   out.append(prediction)
   record={'doc_id':doc_id,'original_doc_id':ids[doc_id],'prediction':prediction,'failure':failure,**trace}
   with (output/'progress.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
  return out
 adapter.LMMClass.generate_until=traced
 model.generate=measured
 pdb.set_trace=nonfinite_breakpoint
 try:
  with TemporaryDirectory(dir=output) as tmp:
   tmp=Path(tmp);shard=tmp/'test.parquet';pq.write_table(table,shard)
   cfg=(source/'scienceqa.yaml').read_text()
   cfg=cfg.replace('dataset_path: lmms-lab/ScienceQA','dataset_path: parquet').replace('dataset_name: ScienceQA-FULL\n','').replace('  token: True','  data_files:\n    test: '+json.dumps([str(shard)]))
   assert 'max_new_tokens: 16' in cfg
   cfg=cfg.replace('max_new_tokens: 16','max_new_tokens: 128')
   (tmp/'scienceqa.yaml').write_text(cfg);shutil.copyfile(source/'utils.py',tmp/'utils.py')
   wrapper=adapter.LMMClass(str(model_path),model)
   result=evaluator.simple_evaluate(model=wrapper,tasks=['scienceqa'],num_fewshot=0,batch_size=1,limit=None,gen_kwargs='max_new_tokens=128',log_samples=True,task_manager=TaskManager(include_path=str(tmp),include_defaults=False),cli_args=SimpleNamespace(output_path=str(output),process_with_media=False))
  samples=result.pop('samples');ss=samples['scienceqa'];assert len(ss)==len(ids)
  records=[]
  for item in ss:
   i=int(item['doc_id']);records.append({'original_doc_id':ids[i],'has_image':table['image'][i].as_py() is not None,'score':float(item['exact_match']),'sample':item})
  assert sorted(r['original_doc_id'] for r in records)==ids
  manifest={'run_id':run_id,'dataset':str(DATA),'sha256':sha(DATA),'subset':part,'original_doc_ids':ids,
            'max_new_tokens':128,'eos_bias':0,'yaml_sha256':sha(source/'scienceqa.yaml'),
            'scorer_sha256':sha(source/'utils.py'),'adapter_sha256':sha(Path(adapter.__file__)),
            'evaluation_sha256':sha(Path(__file__)), 'dtype':str(model.dtype),
            'attention':model.config._attn_implementation}
  for filename,value in [('samples.json',samples),('records.json',records),('manifest.json',manifest),('summary.json',result)]:
   temp=output/(filename+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str))
   temp.replace(output/filename)
  return result
 finally:
  adapter.LMMClass.generate_until=original
  model.generate=generate
  pdb.set_trace=debugger

def merge(dirs,output):
 records=[];digests=set();run_ids=set()
 for directory in dirs:
  d=Path(directory);manifest=json.loads((d/'manifest.json').read_text());assert manifest['max_new_tokens']==128;digests.add(manifest['sha256']);run_ids.add(manifest['run_id']);records+=json.loads((d/'records.json').read_text())
 assert len(run_ids)==1 and len(digests)==1 and len(records)==4241 and {r['original_doc_id'] for r in records}==set(range(4241))
 assert len({r['original_doc_id'] for r in records})==len(records)
 report={'count':4241,'score':sum(r['score'] for r in records)/4241,'image':{},'text':{}}
 for flag,name in ((True,'image'),(False,'text')):
  group=[r for r in records if r['has_image']==flag];report[name]={'count':len(group),'score':sum(r['score'] for r in group)/len(group)}
 out=Path(output);out.mkdir(parents=True,exist_ok=False)
 (out/'summary.json').write_text(json.dumps(report,indent=2));(out/'records.json').write_text(json.dumps(sorted(records,key=lambda r:r['original_doc_id']),default=str))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['cpu-check','bf16','a4','merge']);p.add_argument('--root',default=str(Path.home()/'masquant-repro'));p.add_argument('--output',required=True);p.add_argument('--subset',choices=['all','image','text'],default='all');p.add_argument('--inputs',nargs='*');a=p.parse_args()
 root=Path(a.root);sys.path[:0]=[str(root),str(root/'author/masquant')]
 if a.mode=='cpu-check':cpu_check(a.output)
 elif a.mode=='merge':merge(a.inputs,a.output)
 elif a.mode=='a4':
  import main as author_main,runpy
  path=root/'models/Qwen2.5-VL-3B-Instruct';scales=next((root/'results/w4a4-work/training').rglob('mas_parameters.pth'))
  os.environ['inference_mode']='split_scales'
  author_main.evaluate=lambda llm,args,logger:evaluate_model(path,llm.model,a.output,subset=a.subset)
  sys.argv=['infer_mas.py','--model',str(path),'--net','qwen2.5-vl-3b','--mode','infer','--wbits','4','--abits','4','--quantize','--LR','--rank','.2','--quant_cmc','0','--scales_path',str(scales),'--save_low_rank_adapters',str(root/'results/w4a4-work/cmc-rank02.pt'),'--output_dir',str(Path(a.output).resolve()/'loader')]
  os.chdir(root/'author/masquant');runpy.run_path(str(root/'author/masquant/infer_mas.py'),run_name='__main__')
 else:
  import torch
  from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
  path=root/'models/Qwen2.5-VL-3B-Instruct'
  model=Qwen2_5_VLForConditionalGeneration.from_pretrained(path,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='flash_attention_2').eval().cuda()
  evaluate_model(path,model,a.output,subset=a.subset)
