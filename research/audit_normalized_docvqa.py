"""Paired document-cluster intervals for the four frozen DocVQA arms."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def paired(new,old,groups,k):
    delta=new-old; totals=np.bincount(groups,weights=delta,minlength=k);counts=np.bincount(groups,minlength=k)
    rng=np.random.default_rng(20261204);boot=[]
    for start in range(0,20000,200):
        draw=rng.integers(0,k,size=(min(200,20000-start),k));boot.extend(100*totals[draw].sum(1)/counts[draw].sum(1))
    ci=np.quantile(boot,[.025,.975]);return {'gain_pp':100*float(delta.mean()),'document_bootstrap_95ci_pp':ci.tolist(),'bootstrap_replicates':20000,'seed':20261204,'wins':int(np.count_nonzero(delta>1e-12)),'losses':int(np.count_nonzero(delta< -1e-12)),'ties':int(np.count_nonzero(abs(delta)<=1e-12))}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('work',type=Path);a=ap.parse_args();work=a.work
    spec=read(work/'registered.json');plan=read(work/'data/plan.json');docs,groups=np.unique(plan['source_documents'],return_inverse=True);vectors={};scores={};reference=None
    for name,arm in spec['arms'].items():
        out=work/'attempts'/(name+'.try001')/'results';done=read(out/'done.json')
        assert done['verified'] and done['registered_sha256']==sha(work/'registered.json') and not lines(out/'failures.jsonl')
        assert done['cmc_bf16_bytes']==arm['cmc_bf16_bytes'] and done['smoothing_sha256']==arm['scales_sha256']
        assert done['input_tensor_trace_sha256']==sha(out/'input_tensor_trace.jsonl')
        traces=lines(out/'input_tensor_trace.jsonl');assert [r['question_id'] for r in traces]==plan['question_ids']
        inputs=[r['inputs'] for r in traces]
        if reference is None:reference=inputs
        assert reference==inputs
        samples=read(out/'samples.json')['docvqa_val'];assert [r['doc']['questionId'] for r in samples]==plan['question_ids']
        values=np.array([r['anls'] for r in samples],dtype=float);assert len(values)==256 and np.isfinite(values).all()
        value=100*float(values.mean());assert math.isclose(value,done['official_anls_percent'],abs_tol=1e-9,rel_tol=0)
        vectors[name]=values;scores[name]={'official_anls_percent':value,'cmc_bf16_bytes':arm['cmc_bf16_bytes'],'done_sha256':sha(out/'done.json')}
    result={'verified':True,'questions':256,'source_documents':len(docs),'prior_source_documents_excluded':spec['excluded_previous_source_documents'],'four_input_tensors_match_all_arms':True,'scores':scores,
            'primary_normalized_minus_legacy_high':paired(vectors['normalized-high'],vectors['legacy-high'],groups,len(docs)),
            'secondary_normalized_minus_legacy_low':paired(vectors['normalized-low'],vectors['legacy-low'],groups,len(docs)),
            'registered_sha256':sha(work/'registered.json'),'scope':'Fresh document confirmation of the entire calibration change at two separate fixed budgets; not a loss-only ablation; secondary interval is exploratory'}
    (work/'docvqa-paired.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
