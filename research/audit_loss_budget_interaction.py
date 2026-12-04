"""Post hoc matched-A4 loss x CMC-budget interaction, no additional inference."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

BASE=Path('/homeB/wujiaheng');OUT=BASE/'masquant-token-weight-audit-20261204'


def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def main():
    sys.path.insert(0,str(BASE/'masquant-factorial-20261204'))
    from audit_calibration_budget_interaction import interval
    stages={('author','high'):'masquant-author-loss-modal-full-20261204',('mean','high'):'masquant-normalized-modal-full-20261204',
            ('author','low'):'masquant-author-loss-modal-low-full-20261204',('mean','low'):'masquant-normalized-modal-low-full-20261204'}
    values={};tensors={};sources={};results={}
    for arm,name in stages.items():
        work=BASE/name;report=read(work/'full-results.json');assert report['verified']
        sources[str(work/'full-results.json')]=hashlib.sha256((work/'full-results.json').read_bytes()).hexdigest()
        for task in ['textvqa','ocrbench']:
            rows=lines(work/(task+'-all-scores.jsonl'));assert [r['original_doc_id'] for r in rows]==list(range(5000 if task=='textvqa' else 1000))
            values[arm,task]=rows;trace={}
            for part,info in report['sources'].items():
                if not part.startswith(task):continue
                for row in lines(Path(info['path'])/'input_tensor_trace.jsonl'):
                    assert row['original_doc_id'] not in trace;trace[row['original_doc_id']]=row['inputs']
            tensors[arm,task]=trace
    for task in ['textvqa','ocrbench']:
        reference=tensors[('mean','low'),task]
        for arm in stages:assert tensors[arm,task]==reference
        rows=values[('mean','low'),task]
        if task=='textvqa':
            for arm in stages:assert [(r['question_id'],r['image_id']) for r in values[arm,task]]==[(r['question_id'],r['image_id']) for r in rows]
        arrays={arm:np.array([r['score'] for r in values[arm,task]]) for arm in stages}
        delta=(arrays['mean','low']-arrays['author','low'])-(arrays['mean','high']-arrays['author','high'])
        labels=[r['image_id'] for r in rows] if task=='textvqa' else [reference[i]['pixel_values']['sha256'] for i in range(1000)]
        results[task]={**interval(delta,labels),'loss_gain_high_pp':100*float((arrays['mean','high']-arrays['author','high']).mean()),
                       'loss_gain_low_pp':100*float((arrays['mean','low']-arrays['author','low']).mean())}
    output={'verified':True,'scope':'Post hoc interaction of loss and CMC budget: (mean-low minus author-low) minus (mean-high minus author-high). All arms use matched A4 calibration and fixed ordering. Positive means the observed loss gain is larger at low compensation storage; not independent confirmation.',
            'all_four_input_tensors_match_across_four_arms':True,'results':results,'bootstrap_replicates':20000,'seed':20261204,'source_sha256':sources}
    (OUT/'matched-loss-budget-interaction.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output),flush=True)


if __name__=='__main__':main()
