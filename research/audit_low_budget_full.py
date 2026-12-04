"""Frozen low-CMC reference comparison, with paired cluster confidence intervals."""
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
    return {'questions':len(delta),'clusters':k,'new_percent':100*float(new.mean()),'legacy_percent':100*float(old.mean()),'gain_pp':100*float(delta.mean()),'paired_cluster_bootstrap95_pp':np.quantile(boot,[.025,.975]).tolist(),'two_contrast_bonferroni97_5_pp':np.quantile(boot,[.0125,.9875]).tolist(),'replicates':20000,'seed':20261204}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('work',type=Path);ap.add_argument('--wait',action='store_true');a=ap.parse_args();w=a.work
    while not (w/'full-results.json').exists():
        if not a.wait:raise RuntimeError('Complete validated low-budget result required')
        if (w/'status.json').exists() and read(w/'status.json').get('failed'):raise RuntimeError('Partition needs review')
        time.sleep(30)
    complete=read(w/'full-results.json');spec=read(w/'registered.json');assert complete['verified'] and complete['rank_ratio']==.05 and complete['cmc_bf16_bytes']==262545408
    base=w.parent/'masquant-budget-20261202';old={};sources={};prompt_matches=0
    traces={r['original_doc_id']:r['inputs'] for name,source in complete['sources'].items() if name.startswith('textvqa') for r in lines(Path(source['path'])/'input_tensor_trace.jsonl')}
    for i in range(4):
        p=base/f'rank05-full-text-part{i}';done=read(p/'done.json');plan=read(p/'holdout_manifest.json');samples=read(p/'samples.json')['textvqa_val'];tokens=lines(p/'token_trace.jsonl')
        assert done['rank_ratio']==.05 and done['cmc_bf16_bytes']==262545408 and done['scales_per_token']==13104 and done['eos_bias']==0 and not lines(p/'failures.jsonl')
        assert len(samples)==len(tokens)==len(plan['original_doc_ids'])
        for j,(row,token) in enumerate(zip(samples,tokens)):
            oid=plan['original_doc_ids'][j];assert oid not in old and row['doc_id']==token['doc_id']==j
            old[oid]={'score':float(row['exact_match']),'question_id':row['doc']['question_id'],'image_id':row['doc']['flickr_original_url']}
            ids=np.asarray(token['input_ids'],dtype=np.int64).reshape(1,-1);h=hashlib.sha256(str((tuple(ids.shape),'torch.int64')).encode());h.update(ids.tobytes());assert h.hexdigest()==traces[oid]['input_ids']['sha256'];prompt_matches+=1
        sources[str(p)]={'done_sha256':sha(p/'done.json'),'samples_sha256':sha(p/'samples.json'),'token_trace_sha256':sha(p/'token_trace.jsonl')}
    current=lines(w/'textvqa-all-scores.jsonl');assert set(old)==set(range(5000)) and [r['original_doc_id'] for r in current]==list(range(5000))
    assert [(r['question_id'],r['image_id']) for r in current]==[(old[i]['question_id'],old[i]['image_id']) for i in range(5000)]
    nv=np.array([r['score'] for r in current]);ov=np.array([old[i]['score'] for i in range(5000)]);labels=np.array([r['image_id'] for r in current]);assert abs(100*ov.mean()-59.852)<1e-9
    text=paired(nv,ov,labels);dev=set(read(Path(spec['calibration_stage'])/'pilot-r005/evaluation-plan.json')['image_ids']);keep=np.array([label not in dev for label in labels]);excluded=paired(nv[keep],ov[keep],labels[keep])
    p=base/'rank05-full-ocrbench';done=read(p/'done.json');assert done['rank_ratio']==.05 and done['cmc_bf16_bytes']==262545408 and not lines(p/'failures.jsonl')
    samples=read(p/'samples.json')['ocrbench'];current=lines(w/'ocrbench-all-scores.jsonl');assert [r['doc_id'] for r in samples]==[r['original_doc_id'] for r in current]==list(range(1000))
    ov=np.array([r['ocrbench_accuracy']['score'] for r in samples],dtype=float);nv=np.array([r['score'] for r in current]);assert abs(100*ov.mean()-63.9)<1e-9
    inp=lines(Path(complete['sources']['ocrbench']['path'])/'input_tensor_trace.jsonl');ocr=paired(nv,ov,[r['inputs']['pixel_values']['sha256'] for r in inp]);sources[str(p)]={'done_sha256':sha(p/'done.json'),'samples_sha256':sha(p/'samples.json')}
    result={'verified':True,'rank_ratio':.05,'cmc_bf16_bytes_each':262545408,'textvqa_primary':text,'ocrbench_secondary':ocr,'textvqa_excluding_development_images_sensitivity':excluded,'textvqa_question_image_prompt_matches':prompt_matches,'registered_sha256':sha(w/'registered.json'),'new_aggregate_sha256':sha(w/'full-results.json'),'historical_sources':sources,'scope':'Full low-budget characterization after fresh DocVQA secondary gain; known development pilot was slightly worse. Same inference grouping and CMC storage, but calibration activation width and modality loss both changed; historical pixels not tensor-hashed. Report both tasks without winner selection.'}
    (w/'low-budget-paired.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
