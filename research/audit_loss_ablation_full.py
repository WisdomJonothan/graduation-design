"""Compare normalized versus author loss with matched A4 training and grouping."""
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
    ap=argparse.ArgumentParser();ap.add_argument('work',type=Path);ap.add_argument('--wait',action='store_true');a=ap.parse_args();control=a.work;spec=read(control/'registered.json');candidate=Path(spec['comparison_candidate_work'])
    while not all((w/'full-results.json').exists() for w in [control,candidate]):
        if not a.wait:raise RuntimeError('Both complete validated full results required')
        if read(control/'status.json').get('failed'):raise RuntimeError('Control partition needs review')
        time.sleep(30)
    sys.path.insert(0,str(candidate));from audit_normalized_full import paired
    import numpy as np
    control_result=read(control/'full-results.json');candidate_result=read(candidate/'full-results.json');other=read(candidate/'registered.json')
    assert spec['profile']['loss']=='author_half' and other['profile']['loss']=='modal_mean'
    assert spec['profile']['order']==other['profile']['order']=='modal' and spec['profile']['activation_bits']==other['profile']['activation_bits']==4
    assert spec['ordering_origin_sha256']==other['ordering_origin_sha256'] and control_result['cmc_bf16_bytes']==candidate_result['cmc_bf16_bytes']==1027104768
    output={};matched={}
    for dataset in ['textvqa','ocrbench']:
        cv=lines(candidate/(dataset+'-all-scores.jsonl'));av=lines(control/(dataset+'-all-scores.jsonl'));assert [r['original_doc_id'] for r in cv]==[r['original_doc_id'] for r in av]
        if dataset=='textvqa':
            assert [(r['question_id'],r['image_id']) for r in cv]==[(r['question_id'],r['image_id']) for r in av]
            labels=[r['image_id'] for r in cv]
        def trace(result):
            records={}
            for name,source in result['sources'].items():
                if not name.startswith(dataset):continue
                for row in lines(Path(source['path'])/'input_tensor_trace.jsonl'):
                    assert row['original_doc_id'] not in records;records[row['original_doc_id']]=row['inputs']
            return records
        ct,at=trace(candidate_result),trace(control_result);assert ct==at and len(ct)==len(cv)
        matched[dataset]=len(ct)
        if dataset=='ocrbench':labels=[ct[r['original_doc_id']]['pixel_values']['sha256'] for r in cv]
        output[dataset]=paired(np.array([r['score'] for r in cv]),np.array([r['score'] for r in av]),labels)
    result={'verified':True,'normalized_minus_author_loss':output,'four_actual_input_tensors_match':matched,'cmc_bf16_bytes_each':1027104768,
            'registered_sha256':sha(control/'registered.json'),'candidate_aggregate_sha256':sha(candidate/'full-results.json'),'control_aggregate_sha256':sha(control/'full-results.json'),
            'scope':'Same A4 calibration, grouping, sample cache, optimizer schedule and fixed CMC storage; loss change and its resulting recalibration. Explanatory full-validation ablation registered after normalized candidate full TextVQA was observed; earlier development pilots known. TextVQA primary, OCRBench secondary.'}
    (control/'loss-ablation-paired.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
