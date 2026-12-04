"""Full-task partition through the pinned budget harness, with actual input-tensor traces."""
import argparse
from contextlib import ExitStack
import importlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--part',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--recover-ocr-from',type=Path);ap.add_argument('--gpu-cap-mib',type=int)
 a=ap.parse_args();work,out=a.work.resolve(),a.output.resolve();parent=work.parent;project=Path('/homeC/wujiaheng/masquant-repro')
 sys.path.extend([str(parent/'masquant-normalized-modal64-a4-20261204'),str(parent/'masquant-train-group64-20261203'),str(parent/'masquant-equal-a4-20261203'),str(parent/'masquant-budget-20261202'),str(parent/'masquant-stream-infer-20261201')])
 from factorial_common import read,digest,verify_training,require
 import eval_budget as base
 import eval_train_contiguous64_128 as control
 require(digest(Path(base.__file__))=='eeed720b3c68b59a5818f30fd7f2aa9ae7c27b77cdba3b67fe161c82b9c02c26','Pinned evaluation harness changed')
 spec=read(work/'registered.json');part=spec['parts'][a.part];profile,reg,done=verify_training(Path(spec['calibration_stage']),project)
 rank=spec['rank_ratio'];require(rank in (.05,.2),'Unsupported rank');factor_bytes={.05:262545408,.2:1027104768}[rank]
 require(digest(Path(spec['scales']))==spec['smoothing_sha256']==done['checkpoint_sha256'] and digest(Path(spec['cmc']))==spec['cmc_sha256'] and digest(Path(spec['mapping']))==spec['mapping_sha256'],'Changed full-run assets')
 require(not out.exists() and work in out.parents and spec['zero_weight_mask'] is False,'Fresh original-candidate output required')
 plan=read(part['plan']) if part['dataset']=='textvqa' else None;n=len(part['original_doc_ids']);expected_task='textvqa_val' if plan else 'ocrbench'
 cached={};old_inputs={};recovery=None
 if a.recover_ocr_from:
  require(a.part=='ocrbench' and not plan,'Recovery applies only to the complete OCRBench task')
  source=a.recover_ocr_from.resolve();old_run=read(source/'budget-run.json')
  for key in ('smoothing_sha256','cmc_sha256','mapping_sha256'):require(old_run[key]==spec[key],'Recovery model binding differs')
  require(old_run['full_registration_sha256']==digest(work/'registered.json') and old_run['zero_weight_mask'] is False,'Wrong recovery origin')
  old_rows=[json.loads(s) for s in (source/'predictions.jsonl').read_text().splitlines()];old_fail=[json.loads(s) for s in (source/'failures.jsonl').read_text().splitlines()]
  require([r['doc_id'] for r in old_rows]==list(range(n)) and old_fail and all(r['error']=='OutOfMemoryError' for r in old_fail),'Expected complete source with memory-only failures')
  retry={r['doc_id'] for r in old_fail};require(retry=={r['doc_id'] for r in old_rows if r['failure'] is not None},'Failure manifests disagree')
  cached={r['doc_id']:r['prediction'] for r in old_rows if r['failure'] is None};old_inputs={r['doc_id']:r for r in (json.loads(s) for s in (source/'input_tensor_trace.jsonl').read_text().splitlines())}
  require(set(old_inputs)==set(range(n)),'Original input trace incomplete')
  recovery={'source':str(source),'source_sha256':{name:digest(source/name) for name in ['predictions.jsonl','failures.jsonl','input_tensor_trace.jsonl','budget-run.json']},'reused_successful_answers':len(cached),'regenerated_doc_ids':sorted(retry),'change':'Only GPU memory cap increased; successful answers reused, failed answers regenerated through the same official adapter and checked against original actual inputs'}
 live={};original_configure=base.configure;original_write=base.write_json;stream=[None];current=[None];seen=set()
 def configure(model,*args,**kw):
  require(not live,'Single model install expected');modules=original_configure(model,*args,**kw);live.update(model=model,modules=modules)
  require(all(not hasattr(m.act_quantizer,'_zero_weight_columns') for _,m in modules),'Diagnostic mask leaked into full candidate')
  return modules
 def writer(path,record):
  if path.name in ('budget-run.json','done.json'):
   require(record['rank_ratio']==rank and record['scales_per_token']==13104 and record['cmc_bf16_bytes']==factor_bytes and record['smoothing_sha256']==spec['smoothing_sha256'] and record['mapping_sha256']==spec['mapping_sha256'],'Runtime does not match selected pilot')
   record={**record,'profile':profile,'full_registration_sha256':digest(work/'registered.json'),'part':a.part,'questions':n,
           'calibration_stage':spec['calibration_stage'],'evaluation_wrapper_sha256':digest(Path(__file__)),
           'cmc_sha256':spec['cmc_sha256'],'ordering_origin_sha256':spec['ordering_origin_sha256'],'zero_weight_mask':False}
   if recovery:record['memory_recovery']=recovery
  if path.name=='budget-run.json':
   task=importlib.import_module('textvqa_by_manifest' if plan else 'ocr_full_candidate');cls=task.adapter.LMMClass
   generate=live['model'].generate;until=cls.generate_until
   stream[0]=(out/'input_tensor_trace.jsonl').open('x',encoding='utf8')
   if recovery:
    old_tokens=[json.loads(s) for s in (a.recover_ocr_from/'token_trace.jsonl').read_text().splitlines()]
    require({r['doc_id'] for r in old_tokens}==set(cached),'Successful token trace does not cover reused answers')
    (out/'token_trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in old_tokens))
   def request(adapter,requests):
    require(len(requests)==1 and current[0] is None,'One formal request at a time')
    local=int(requests[0].args[3]);require(0<=local<n and requests[0].args[4]==expected_task,'Wrong formal request')
    if local in cached:
     require(local not in seen,'Duplicate reused request');stream[0].write(json.dumps(old_inputs[local])+'\n');stream[0].flush();seen.add(local)
     return [cached[local]]
    current[0]=local
    try:return until(adapter,requests)
    finally:current[0]=None
   def tracked(*args,**kwargs):
    local=current[0];require(local is not None and local not in seen and not args,'Unexpected generate outside official evaluation')
    inputs={k:control.tensor_record(kwargs[k]) for k in control.TENSOR_KEYS}
    if recovery:require(inputs==old_inputs[local]['inputs'],'Retry changed actual inputs')
    row={'doc_id':local,'original_doc_id':part['original_doc_ids'][local],
         'question_id':plan['question_ids'][local] if plan else None,'inputs':inputs}
    stream[0].write(json.dumps(row)+'\n');stream[0].flush();seen.add(local)
    return generate(**kwargs)
   stack.enter_context(patch.object(cls,'generate_until',request));stack.enter_context(patch.object(live['model'],'generate',tracked))
  if path.name=='done.json':
   require(seen==set(range(n)),'Incomplete actual input trace');stream[0].close()
   result=read(out/'summary.json');samples=read(out/'samples.json')[expected_task]
   require([int(r['doc_id']) for r in samples]==list(range(n)) and not (out/'failures.jsonl').read_text().strip(),'Incomplete official sample coverage')
   if plan:
    scores=[r['exact_match'] for r in samples];metric=result['results'][expected_task]['exact_match,none']
    require([r['doc']['question_id'] for r in samples]==plan['question_ids'] and [r['doc']['flickr_original_url'] for r in samples]==plan['image_ids'],'Wrong original questions/images')
   else:
    scores=[r['ocrbench_accuracy']['score'] for r in samples];metric=result['results'][expected_task]['ocrbench_accuracy,none']
    with (out/'per_question_scores.jsonl').open('x') as f:
     for i,score in enumerate(scores):f.write(json.dumps({'doc_id':i,'original_doc_id':i,'score':score})+'\n')
   require(math.isclose(metric,math.fsum(scores)/n,rel_tol=0,abs_tol=1e-10),'Official aggregate differs from per-question scores')
   record.update(verified=True,official_score_percent=100*metric,input_tensor_trace_sha256=digest(out/'input_tensor_trace.jsonl'),per_question_scores_sha256=digest(out/'per_question_scores.jsonl'))
  original_write(path,record)
 argv=['eval_budget.py','--root',str(project),'--work',str(work),'--fit-dir','fit','--method','group64-modal','--rank',str(rank),
       '--scales',spec['scales'],'--cmc',spec['cmc'],'--mapping',spec['mapping'],'--dataset',part['dataset'],'--output',str(out),
       '--gpu-cap-mib',str(a.gpu_cap_mib or part['cap_mib']),'--fast-decode','--verify']
 if plan:argv+=['--plan',part['plan']]
 with ExitStack() as stack:
  stack.enter_context(patch.object(base,'configure',configure));stack.enter_context(patch.object(base,'write_json',writer));stack.enter_context(patch.object(sys,'argv',argv))
  try:base.main()
  finally:
   if stream[0] and not stream[0].closed:stream[0].close()


if __name__=='__main__':main()
