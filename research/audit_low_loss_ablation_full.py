"""Matched loss contrast at fixed low CMC budget, using complete official outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('work',type=Path);ap.add_argument('--wait',action='store_true');a=ap.parse_args();control=a.work
    while not (control/'registered.json').exists():time.sleep(5)
    spec=read(control/'registered.json');candidate=Path(spec['comparison_candidate_work'])
    while not all((p/'full-results.json').exists() for p in [control,candidate]):
        if not a.wait:raise RuntimeError('Both complete outputs required')
        if (control/'status.json').exists() and read(control/'status.json').get('failed'):raise RuntimeError('Partition needs review')
        time.sleep(30)
    sys.path.insert(0,str(candidate));from audit_low_budget_full import paired
    import numpy as np
    aresult=read(control/'full-results.json');nresult=read(candidate/'full-results.json');other=read(candidate/'registered.json')
    assert spec['profile']['loss']=='author_half' and other['profile']['loss']=='modal_mean'
    assert aresult['rank_ratio']==nresult['rank_ratio']==.05 and aresult['cmc_bf16_bytes']==nresult['cmc_bf16_bytes']==262545408
    assert spec['ordering_origin_sha256']==other['ordering_origin_sha256'] and spec['profile']['activation_bits']==other['profile']['activation_bits']==4
    results={};matches={}
    for dataset in ['textvqa','ocrbench']:
        av=lines(control/(dataset+'-all-scores.jsonl'));nv=lines(candidate/(dataset+'-all-scores.jsonl'));assert [r['original_doc_id'] for r in av]==[r['original_doc_id'] for r in nv]
        def inputs(result):
            out={}
            for name,part in result['sources'].items():
                if not name.startswith(dataset):continue
                for row in lines(Path(part['path'])/'input_tensor_trace.jsonl'):
                    assert row['original_doc_id'] not in out;out[row['original_doc_id']]=row['inputs']
            return out
        ai,ni=inputs(aresult),inputs(nresult);assert ai==ni and len(ai)==len(av);matches[dataset]=len(ai)
        if dataset=='textvqa':
            assert [(r['question_id'],r['image_id']) for r in av]==[(r['question_id'],r['image_id']) for r in nv];labels=[r['image_id'] for r in nv]
        else:labels=[ni[r['original_doc_id']]['pixel_values']['sha256'] for r in nv]
        results[dataset]=paired(np.array([r['score'] for r in nv]),np.array([r['score'] for r in av]),labels)
    record={'verified':True,'rank_ratio':.05,'cmc_bf16_bytes_each':262545408,'normalized_minus_author_loss':results,'four_input_tensors_match':matches,'registered_sha256':sha(control/'registered.json'),'normalized_aggregate_sha256':sha(candidate/'full-results.json'),'author_aggregate_sha256':sha(control/'full-results.json'),'scope':'Explanatory loss ablation at the same A4 training, grouping and low CMC storage; registered after normalized low outcomes were observed. TextVQA primary, OCRBench secondary; family2 intervals supplementary.'}
    (control/'low-loss-ablation-paired.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)


if __name__=='__main__':main()
