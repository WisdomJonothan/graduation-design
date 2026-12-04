"""Explain the loss effect on the already observed fixed DocVQA cohort."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np


def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    w=Path(sys.argv[1]);spec=read(w/'registered.json');reference=Path(spec['normalized_reference_work']);plan=read(w/'data/plan.json');docs,g=np.unique(plan['source_documents'],return_inverse=True);k=len(docs);counts=np.bincount(g);results={}
    for budget in ['high','low']:
        author=w/'attempts'/('author-'+budget+'.try001')/'results';normal=reference/'attempts'/('normalized-'+budget+'.try001')/'results';vectors=[];baseline=None
        for path in [normal,author]:
            done=read(path/'done.json');assert done['verified'] and not lines(path/'failures.jsonl')
            assert done['cmc_bf16_bytes']=={ 'high':1027104768,'low':262545408}[budget] and sha(path/'input_tensor_trace.jsonl')==done['input_tensor_trace_sha256']
            inputs=lines(path/'input_tensor_trace.jsonl');assert [r['question_id'] for r in inputs]==plan['question_ids']
            if baseline is None:baseline=inputs
            assert inputs==baseline
            samples=read(path/'samples.json')['docvqa_val'];assert [r['doc']['questionId'] for r in samples]==plan['question_ids'];vectors.append(np.array([r['anls'] for r in samples]))
        delta=vectors[0]-vectors[1];totals=np.bincount(g,weights=delta,minlength=k);rng=np.random.default_rng(20261204);boot=[]
        for _ in range(100):
            draw=rng.integers(0,k,size=(200,k));boot.extend(100*totals[draw].sum(1)/counts[draw].sum(1))
        results[budget]={'normalized_anls_percent':100*float(vectors[0].mean()),'author_loss_anls_percent':100*float(vectors[1].mean()),'normalized_minus_author_loss_pp':100*float(delta.mean()),'paired_document95ci_pp':np.quantile(boot,[.025,.975]).tolist(),'family2_bonferroni97_5ci_pp':np.quantile(boot,[.0125,.9875]).tolist(),'source_done_sha256':{'normalized':sha(normal/'done.json'),'author':sha(author/'done.json')}}
    result={'verified':True,'questions':256,'documents':k,'comparisons':results,'registered_sha256':sha(w/'registered.json'),'scope':'Explanatory same-A4-calibration loss ablations at two fixed budgets on the already observed DocVQA cohort, not a new independent test. Both budget outcomes reported. Bootstrap20000,seed20261204.'}
    (w/'author-loss-docvqa-paired.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
