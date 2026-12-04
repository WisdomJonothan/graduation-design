"""Matched new-document confirmation at two fixed CMC budgets."""
import argparse
from contextlib import ExitStack
import importlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--arm',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    work=a.work.resolve();parent=work.parent;project=Path('/homeC/wujiaheng/masquant-repro');out=a.output.resolve()
    sys.path.extend([str(parent/'masquant-normalized-modal64-a4-20261204'),str(parent/'masquant-train-group64-20261203'),str(parent/'masquant-equal-a4-20261203'),str(parent/'masquant-budget-20261202'),str(parent/'masquant-stream-infer-20261201')])
    from factorial_common import read,digest,require
    import eval_budget as base
    import eval_train_contiguous64_128 as control
    require(digest(Path(base.__file__))=='eeed720b3c68b59a5818f30fd7f2aa9ae7c27b77cdba3b67fe161c82b9c02c26','Pinned harness changed')
    spec=read(work/'registered.json');arm=spec['arms'][a.arm];plan=read(work/'data/plan.json');n=len(plan['question_ids'])
    require(n==256 and not out.exists() and work in out.parents,'Fresh registered output required')
    for key in ('scales','cmc','mapping'):
        require(digest(Path(arm[key]))==arm[key+'_sha256'],'Assets changed: '+key)
    for key,value in spec['data_sha256'].items():require(digest(work/'data'/key)==value,'Data changed')
    live={};seen=set();stream=[None];current=[None];configure=base.configure;write=base.write_json
    def checked_configure(model,*args,**kwargs):
        modules=configure(model,*args,**kwargs);live['model']=model
        require(len(modules)==252 and all(m.weight_quantizer.n_bits==m.act_quantizer.n_bits==4 for _,m in modules),'Wrong W4A4 coverage')
        require(all(not hasattr(m.act_quantizer,'_zero_weight_columns') for _,m in modules),'Diagnostic mask leaked')
        require(sum(t.numel()*t.element_size() for _,m in modules for t in (m.Lv,m.Rv) if t is not None)==arm['cmc_bf16_bytes'],'Wrong compensation budget')
        return modules
    def writer(path,record):
        if path.name in ('budget-run.json','done.json'):
            require(record['smoothing_sha256']==arm['scales_sha256'] and record['mapping_sha256']==arm['mapping_sha256'] and record['cmc_bf16_bytes']==arm['cmc_bf16_bytes'] and record['rank_ratio']==arm['rank'],'Wrong arm binding')
            require(record['dataset']=='docvqa' and record['max_new_tokens']==32 and record['eos_bias']==0 and record['dtype']=='torch.bfloat16','Changed formal protocol')
            record={**record,'arm':a.arm,'registered_sha256':digest(work/'registered.json'),'cmc_sha256':arm['cmc_sha256'],'zero_weight_mask':False,'questions':n}
        if path.name=='budget-run.json':
            task=importlib.import_module('docvqa_eval');cls=task.adapter.LMMClass;until=cls.generate_until;generate=live['model'].generate
            require(digest(Path(task.__file__))==spec['docvqa_helper_sha256'],'Changed DocVQA helper')
            stream[0]=(out/'input_tensor_trace.jsonl').open('x')
            def request(adapter,requests):
                require(len(requests)==1 and current[0] is None,'One formal request at a time')
                i=int(requests[0].args[3]);require(0<=i<n and requests[0].args[4]=='docvqa_val','Wrong request');current[0]=i
                try:return until(adapter,requests)
                finally:current[0]=None
            def tracked(*args,**kwargs):
                i=current[0];require(i is not None and i not in seen and not args,'Unexpected formal generation')
                row={'doc_id':i,'question_id':plan['question_ids'][i],'inputs':{k:control.tensor_record(kwargs[k]) for k in control.TENSOR_KEYS}}
                stream[0].write(json.dumps(row)+'\n');stream[0].flush();seen.add(i);return generate(**kwargs)
            stack.enter_context(patch.object(cls,'generate_until',request));stack.enter_context(patch.object(live['model'],'generate',tracked))
        if path.name=='done.json':
            require(seen==set(range(n)) and not (out/'failures.jsonl').read_text().strip(),'Incomplete/failed questions');stream[0].close()
            samples=read(out/'samples.json')['docvqa_val'];require([r['doc']['questionId'] for r in samples]==plan['question_ids'],'Wrong questions')
            score=math.fsum(float(r['anls']) for r in samples)/n;require(math.isclose(score,read(out/'summary.json')['results']['docvqa_val']['anls,none'],abs_tol=1e-10,rel_tol=0),'Wrong official aggregate')
            record.update(verified=True,official_anls_percent=100*score,input_tensor_trace_sha256=digest(out/'input_tensor_trace.jsonl'))
        write(path,record)
    argv=['eval_budget.py','--root',str(project),'--work',arm['runtime_work'],'--fit-dir',arm['fit_dir'],'--method','group64-modal','--rank',str(arm['rank']),
          '--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--dataset','docvqa','--docvqa',str(work/'data'),'--output',str(out),'--gpu-cap-mib','22000','--fast-decode','--verify']
    with ExitStack() as stack:
        stack.enter_context(patch.object(base,'configure',checked_configure));stack.enter_context(patch.object(base,'write_json',writer));stack.enter_context(patch.object(sys,'argv',argv))
        try:base.main()
        finally:
            if stream[0] and not stream[0].closed:stream[0].close()


if __name__=='__main__':main()
