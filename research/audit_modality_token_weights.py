"""Audit native loss-mask token counts without loading a model or using a GPU."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import torch

BASE=Path('/homeB/wujiaheng');PROJECT=Path('/homeC/wujiaheng/masquant-repro')
OUT=BASE/'masquant-token-weight-audit-20261204'


def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def record(i,nt,nv):
    assert nt>0 and nv>0
    d=nt+nv
    return {'id':i,'text_tokens':nt,'vision_tokens':nv,'vision_to_text':nv/nt,
            'public_text_mean_coefficient':nt/d,'public_vision_mean_coefficient':.5*nv/d,
            'joint_equal_text_mean_coefficient':nt/d,'joint_equal_vision_mean_coefficient':nv/d,
            'separate_text_mean_coefficient':.5,'separate_vision_mean_coefficient':.5}


def describe(rows):
    keys=['text_tokens','vision_tokens','vision_to_text','public_text_mean_coefficient','public_vision_mean_coefficient']
    result={'examples':len(rows),'text_total':sum(r['text_tokens'] for r in rows),'vision_total':sum(r['vision_tokens'] for r in rows)}
    result['pooled_vision_to_text']=result['vision_total']/result['text_total']
    for key in keys:
        a=np.array([r[key] for r in rows]);result[key]={'mean':float(a.mean()),'median':float(np.median(a)),'min':float(a.min()),'max':float(a.max()),'p10':float(np.quantile(a,.1)),'p90':float(np.quantile(a,.9))}
    return result


def main():
    torch.set_num_threads(2);assert not OUT.exists();OUT.mkdir()
    config=read(PROJECT/'models/Qwen2.5-VL-3B-Instruct/config.json');image_id=config['image_token_id'];merge=config['vision_config']['spatial_merge_size']**2
    cache=PROJECT/'author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache';cache_sha=sha(cache)
    assert cache_sha=='ae7db6a9abae5b97d0150cf1dd28ed157ce39d6a3a7bfcdb36845188c084c48e'
    data=torch.load(cache,map_location='cpu',weights_only=False,mmap=True);assert len(data)==128
    calibration=[];padding=0
    for i,item in enumerate(data):
        ids=item['input_ids'];nv=int((ids==image_id).sum());nt=ids.numel()-nv
        assert int(item['pixel_values'].shape[0])==nv*merge
        if item.get('attention_mask') is not None:padding+=int((item['attention_mask']==0).sum())
        calibration.append(record(i,nt,nv))
    low=BASE/'masquant-normalized-modal-low-full-20261204';complete=read(low/'full-results.json');assert complete['verified']
    current={dataset:lines(low/(dataset+'-all-scores.jsonl')) for dataset in ['textvqa','ocrbench']}
    legacy={}
    for i in range(4):
        p=BASE/'masquant-budget-20261202'/f'rank05-full-text-part{i}';plan=read(p/'holdout_manifest.json');samples=read(p/'samples.json')['textvqa_val']
        for oid,row in zip(plan['original_doc_ids'],samples):legacy['textvqa',oid]=float(row['exact_match'])
    samples=read(BASE/'masquant-budget-20261202/rank05-full-ocrbench/samples.json')['ocrbench']
    for row in samples:legacy['ocrbench',int(row['doc_id'])]=float(row['ocrbench_accuracy']['score'])
    task_rows={'textvqa':{},'ocrbench':{}};text_ids_checked=0
    for name,part in complete['sources'].items():
        dataset='textvqa' if name.startswith('textvqa') else 'ocrbench';p=Path(part['path']);trace=lines(p/'input_tensor_trace.jsonl')
        tokens={r['doc_id']:r for r in lines(p/'token_trace.jsonl')}
        for r in trace:
            oid=r['original_doc_id'];meta=r['inputs'];assert meta['image_grid_thw']['shape']==[1,3]
            patches=meta['pixel_values']['shape'][0];assert patches%merge==0;nv=patches//merge;nt=meta['input_ids']['shape'][-1]-nv
            if dataset=='textvqa':
                ids=tokens[r['doc_id']]['input_ids'];assert sum(t==image_id for t in ids)==nv and len(ids)==nt+nv;text_ids_checked+=1
            assert oid not in task_rows[dataset];task_rows[dataset][oid]=record(oid,nt,nv)
    summary={'scope':'CPU descriptive token-count and algebraic loss-coefficient audit. Native image mask is input_ids==image_token_id, text mask its complement. Counts do not establish gradient ratios or causal QA effects.',
             'source_sha256':{'calibration_cache':cache_sha,'model_config':sha(PROJECT/'models/Qwen2.5-VL-3B-Instruct/config.json'),'native_mask_implementation':sha(PROJECT/'author/masquant/models/modeling_qwen2_5_vl.py'),'full_aggregate':sha(low/'full-results.json')},
             'calibration':describe(calibration),'calibration_padding_positions':padding,'spatial_merge_area':merge,'textvqa_direct_token_id_count_checks':text_ids_checked,'tasks':{}}
    for dataset,rows in task_rows.items():
        n=5000 if dataset=='textvqa' else 1000;assert set(rows)==set(range(n));new=current[dataset];assert [r['original_doc_id'] for r in new]==list(range(n))
        for item in new:rows[item['original_doc_id']].update(new_score=item['score'],legacy_score=legacy[dataset,item['original_doc_id']])
        assert math.isclose(sum(r['new_score'] for r in rows.values())/n*100,complete['official_score_percent'][dataset],abs_tol=1e-9)
        bins=[]
        for lo,hi in [(0,8),(8,16),(16,32),(32,float('inf'))]:
            group=[r for r in rows.values() if lo<=r['vision_to_text']<hi]
            bins.append({'ratio_lower':lo,'ratio_upper':hi if math.isfinite(hi) else None,'questions':len(group),'new_score_percent':100*float(np.mean([r['new_score'] for r in group])) if group else None,'legacy_score_percent':100*float(np.mean([r['legacy_score'] for r in group])) if group else None,'gain_pp':100*float(np.mean([r['new_score']-r['legacy_score'] for r in group])) if group else None})
        summary['tasks'][dataset]={'counts':describe(list(rows.values())),'post_hoc_fixed_ratio_bins':bins,'bin_scope':'Descriptive grouping, not independent tests; image resolution, question type and answer properties may differ between bins.'}
        (OUT/(dataset+'-token-counts.jsonl')).write_text(''.join(json.dumps(rows[i])+'\n' for i in range(n)))
    (OUT/'calibration-token-counts.json').write_text(json.dumps(calibration,indent=2)+'\n');(OUT/'token-weight-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
