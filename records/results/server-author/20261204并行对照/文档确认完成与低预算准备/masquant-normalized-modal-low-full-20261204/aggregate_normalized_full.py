"""Require complete official coverage and reproduce the fixed development pilot."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def aggregate(work):
    spec=read(work/'registered.json'); texts={}; ocr={}; sources={}; traces={}
    rank=spec['rank_ratio'];assert rank in (.05,.2);factor_bytes={.05:262545408,.2:1027104768}[rank]
    for name,part in spec['parts'].items():
        recoveries=read(work/'partition-recoveries.json') if (work/'partition-recoveries.json').exists() else {}
        out=Path(recoveries[name]['output']) if name in recoveries else work/'attempts'/(name+'.try001')/'results'; marker=out/'done.json'
        if not marker.exists():
            return None
        done=read(marker); assert done['verified'] and not lines(out/'failures.jsonl')
        assert done['full_registration_sha256']==digest(work/'registered.json')
        assert done['smoothing_sha256']==spec['smoothing_sha256'] and done['cmc_sha256']==spec['cmc_sha256']
        assert done['rank_ratio']==rank and done['cmc_bf16_bytes']==factor_bytes and done['zero_weight_mask'] is False
        assert done['input_tensor_trace_sha256']==digest(out/'input_tensor_trace.jsonl')
        assert done['per_question_scores_sha256']==digest(out/'per_question_scores.jsonl')
        ids=part['original_doc_ids']; task='textvqa_val' if part['dataset']=='textvqa' else 'ocrbench'
        samples=read(out/'samples.json')[task]; predictions=lines(out/'predictions.jsonl'); inputs=lines(out/'input_tensor_trace.jsonl')
        assert len(samples)==len(predictions)==len(inputs)==len(ids)
        assert [int(r['doc_id']) for r in samples]==[int(r['doc_id']) for r in predictions]==[int(r['doc_id']) for r in inputs]==list(range(len(ids)))
        target=texts if task=='textvqa_val' else ocr
        scores=[]
        for i,(sample,pred,trace) in enumerate(zip(samples,predictions,inputs)):
            original=ids[i]; assert original not in target and trace['original_doc_id']==original and pred['failure'] is None
            score=float(sample['exact_match'] if task=='textvqa_val' else sample['ocrbench_accuracy']['score']); assert math.isfinite(score) and 0<=score<=1
            target[original]={'original_doc_id':original,'score':score,'prediction':pred['prediction'],'part':name}; scores.append(score)
            if task=='textvqa_val':
                target[original].update(question_id=sample['doc']['question_id'],image_id=sample['doc']['flickr_original_url'])
                assert trace['question_id']==sample['doc']['question_id']; traces[original]=trace['inputs']
        metric=read(out/'summary.json')['results'][task]['exact_match,none' if task=='textvqa_val' else 'ocrbench_accuracy,none']
        assert math.isclose(metric,math.fsum(scores)/len(scores),abs_tol=1e-10,rel_tol=0)
        sources[name]={'path':str(out),'done_sha256':digest(marker),'n':len(ids),'official_percent':100*metric}
    assert set(texts)==set(range(5000)) and set(ocr)==set(range(1000))
    pilot=Path(spec['calibration_stage'])/('pilot-r02' if rank==.2 else 'pilot-r005'); plan=read(pilot/'evaluation-plan.json')
    oldpred=lines(pilot/'predictions.jsonl'); oldscores=lines(pilot/'per_question_scores.jsonl'); oldinputs=lines(pilot/'input_tensor_trace.jsonl')
    assert len(oldpred)==len(oldscores)==len(oldinputs)==len(plan['original_doc_ids'])==128
    mismatch=[]
    for i,original in enumerate(plan['original_doc_ids']):
        full=texts[original]
        if not (full['question_id']==plan['question_ids'][i] and full['image_id']==plan['image_ids'][i]
                and full['prediction']==oldpred[i]['prediction'] and full['score']==oldscores[i]['score'] and traces[original]==oldinputs[i]['inputs']):
            mismatch.append(original)
    assert not mismatch, f'Pilot/full mismatch in {len(mismatch)} questions: {mismatch[:10]}'
    result={'verified':True,'questions':{'textvqa':5000,'ocrbench':1000},'official_score_percent':{'textvqa':100*math.fsum(r['score'] for r in texts.values())/5000,'ocrbench':100*math.fsum(r['score'] for r in ocr.values())/1000},
            'rank_ratio':rank,'cmc_bf16_bytes':factor_bytes,'smoothing_sha256':spec['smoothing_sha256'],'cmc_sha256':spec['cmc_sha256'],
            'fixed_development_pilot_reproduced':128,'actual_input_tensors_identical':True,'sources':sources,'registered_sha256':digest(work/'registered.json'),
            'scope':'Complete official validation sets; includes the previously used 128-question development cohort; not an independent test set'}
    for name,rows in [('textvqa',texts),('ocrbench',ocr)]:
        (work/(name+'-all-scores.jsonl')).write_text(''.join(json.dumps(rows[k],ensure_ascii=False)+'\n' for k in sorted(rows)))
    (work/'full-results.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('work',type=Path);ap.add_argument('--wait',action='store_true');a=ap.parse_args()
    while True:
        result=aggregate(a.work)
        if result is not None:
            print(json.dumps(result),flush=True);return
        status=read(a.work/'status.json')
        if status.get('failed'):
            raise RuntimeError(f"Partitions need review: {status['failed']}")
        if not a.wait:
            print('Partitions incomplete; no full score emitted');return
        time.sleep(30)


if __name__=='__main__':main()
