"""Compare complete validation outputs with the same-budget historical A4 control."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np


def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def paired(new,old,labels):
    _,g=np.unique(labels,return_inverse=True);k=int(g.max())+1;delta=new-old
    totals=np.bincount(g,weights=delta,minlength=k);counts=np.bincount(g,minlength=k);rng=np.random.default_rng(20261204);boot=[]
    for _ in range(100):
        draw=rng.integers(0,k,size=(200,k));boot.extend(100*totals[draw].sum(1)/counts[draw].sum(1))
    return {'questions':len(delta),'clusters':k,'candidate_percent':100*float(new.mean()),'historical_percent':100*float(old.mean()),'gain_pp':100*float(delta.mean()),'paired_cluster_bootstrap95_pp':np.quantile(boot,[.025,.975]).tolist(),'replicates':20000,'seed':20261204}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('work',type=Path);ap.add_argument('--wait',action='store_true');a=ap.parse_args();w=a.work
    while not (w/'full-results.json').exists():
        if not a.wait:raise RuntimeError('Complete validated aggregate required')
        if read(w/'status.json').get('failed'):raise RuntimeError('A full partition needs review')
        time.sleep(30)
    aggregate=read(w/'full-results.json');assert aggregate['verified'];spec=read(w/'registered.json')
    base=w.parent/'masquant-full-groups-20261201';old={};sources={};prompt_matches=0
    newtrace={r['original_doc_id']:r['inputs'] for f in sorted((w/'attempts').glob('textvqa*.try001/results/input_tensor_trace.jsonl')) for r in lines(f)}
    for i in range(4):
        p=base/f'calA8-modal-text-part{i}.try1';plan=read(p/'holdout_manifest.json');samples=read(p/'samples.json')['textvqa_val'];tokens=lines(p/'token_trace.jsonl')
        assert len(samples)==len(tokens)==len(plan['original_doc_ids']) and not lines(p/'failures.jsonl')
        for j,(sample,token) in enumerate(zip(samples,tokens)):
            original=plan['original_doc_ids'][j];assert original not in old and sample['doc_id']==token['doc_id']==j
            old[original]={'score':float(sample['exact_match']),'question_id':sample['doc']['question_id'],'image_id':sample['doc']['flickr_original_url']}
            ids=np.asarray(token['input_ids'],dtype=np.int64).reshape(1,-1)
            h=hashlib.sha256(str((tuple(ids.shape),'torch.int64')).encode());h.update(ids.tobytes())
            assert h.hexdigest()==newtrace[original]['input_ids']['sha256'];prompt_matches+=1
        sources[str(p)]={'samples_sha256':sha(p/'samples.json'),'token_trace_sha256':sha(p/'token_trace.jsonl')}
    assert set(old)==set(range(5000));current=lines(w/'textvqa-all-scores.jsonl');assert [r['original_doc_id'] for r in current]==list(range(5000))
    for r in current:
        previous=old[r['original_doc_id']];assert r['question_id']==previous['question_id'] and r['image_id']==previous['image_id']
    nv=np.array([r['score'] for r in current]);ov=np.array([old[i]['score'] for i in range(5000)]);labels=np.array([r['image_id'] for r in current]);assert abs(100*ov.mean()-61.652)<1e-9
    text=paired(nv,ov,labels);dev=set(read(Path(spec['calibration_stage'])/'pilot-r02/evaluation-plan.json')['image_ids']);keep=np.array([label not in dev for label in labels]);remaining=paired(nv[keep],ov[keep],labels[keep])
    p=base/'calA8-modal-ocrbench.try1';oldocr=read(p/'samples.json')['ocrbench'];currentocr=lines(w/'ocrbench-all-scores.jsonl');assert len(oldocr)==len(currentocr)==1000 and not lines(p/'failures.jsonl')
    assert [r['doc_id'] for r in oldocr]==[r['original_doc_id'] for r in currentocr]==list(range(1000))
    ov=np.array([r['ocrbench_accuracy']['score'] for r in oldocr],dtype=float);nv=np.array([r['score'] for r in currentocr],dtype=float);assert abs(100*ov.mean()-67.8)<1e-9
    traces=lines(Path(aggregate['sources']['ocrbench']['path'])/'input_tensor_trace.jsonl');ocr=paired(nv,ov,[r['inputs']['pixel_values']['sha256'] for r in traces]);sources[str(p)]={'samples_sha256':sha(p/'samples.json')}
    result={'verified':True,'same_cmc_bf16_bytes':1027104768,'textvqa_full':text,'textvqa_excluding_all_development_images':remaining,'ocrbench_full':ocr,'textvqa_question_image_and_prompt_matches':prompt_matches,'historical_sources':sources,'new_aggregate_sha256':sha(w/'full-results.json'),'scope':'Complete validation comparison of the entire new calibration. Same group64 ordering and CMC storage; historical control uses A8-trained smoothing, new candidate A4 training plus separate modality means. Excluding development images is a sensitivity analysis, not an independent dataset. Historical pixels were not tensor-hashed.'}
    (w/'full-paired.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
