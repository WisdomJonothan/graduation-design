"""Post hoc paired interaction of calibration choice and CMC storage."""
from pathlib import Path
import hashlib
import json
import numpy as np

BASE=Path('/homeB/wujiaheng');OUT=BASE/'masquant-token-weight-audit-20261204'
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def interval(delta,labels):
    _,g=np.unique(labels,return_inverse=True);k=int(g.max())+1;count=np.bincount(g);sums=np.bincount(g,weights=delta,minlength=k);rng=np.random.default_rng(20261204);boot=[]
    for _ in range(100):
        draw=rng.integers(0,k,size=(200,k));boot.extend(100*sums[draw].sum(1)/count[draw].sum(1))
    return {'interaction_pp':100*float(delta.mean()),'paired_cluster95_pp':np.quantile(boot,[.025,.975]).tolist(),'family_two_tasks97_5_pp':np.quantile(boot,[.0125,.9875]).tolist(),'clusters':k,'questions':len(delta)}


def main():
    work={'low':BASE/'masquant-normalized-modal-low-full-20261204','high':BASE/'masquant-normalized-modal-full-20261204'};source={};new={};old={};input_records={}
    for budget,w in work.items():
        complete=read(w/'full-results.json');assert complete['verified'];source[str(w/'full-results.json')]=sha(w/'full-results.json')
        for task in ['textvqa','ocrbench']:
            rows=lines(w/(task+'-all-scores.jsonl'));new[budget,task]=rows;inputs={}
            for part,part_source in complete['sources'].items():
                if not part.startswith(task):continue
                for row in lines(Path(part_source['path'])/'input_tensor_trace.jsonl'):
                    assert row['original_doc_id'] not in inputs;inputs[row['original_doc_id']]=row['inputs']
            input_records[budget,task]=inputs
    for budget in ['high','low']:
        text={}
        for k in range(4):
            p=(BASE/'masquant-full-groups-20261201'/f'calA8-modal-text-part{k}.try1') if budget=='high' else (BASE/'masquant-budget-20261202'/f'rank05-full-text-part{k}')
            plan=read(p/'holdout_manifest.json');samples=read(p/'samples.json')['textvqa_val'];assert len(samples)==len(plan['original_doc_ids']) and not lines(p/'failures.jsonl')
            for oid,row in zip(plan['original_doc_ids'],samples):text[oid]={'score':row['exact_match'],'question_id':row['doc']['question_id'],'image_id':row['doc']['flickr_original_url']}
            source[str(p/'samples.json')]=sha(p/'samples.json')
        old[budget,'textvqa']=text
        p=(BASE/'masquant-full-groups-20261201/calA8-modal-ocrbench.try1') if budget=='high' else (BASE/'masquant-budget-20261202/rank05-full-ocrbench')
        rows=read(p/'samples.json')['ocrbench'];assert [r['doc_id'] for r in rows]==list(range(1000)) and not lines(p/'failures.jsonl');old[budget,'ocrbench']={i:{'score':r['ocrbench_accuracy']['score']} for i,r in enumerate(rows)};source[str(p/'samples.json')]=sha(p/'samples.json')
    results={}
    for task in ['textvqa','ocrbench']:
        n=5000 if task=='textvqa' else 1000;assert input_records['high',task]==input_records['low',task]
        arrays={}
        for budget in ['high','low']:
            assert [r['original_doc_id'] for r in new[budget,task]]==list(range(n)) and set(old[budget,task])==set(range(n))
            if task=='textvqa':assert [(r['question_id'],r['image_id']) for r in new[budget,task]]==[(old[budget,task][i]['question_id'],old[budget,task][i]['image_id']) for i in range(n)]
            arrays['new_'+budget]=np.array([r['score'] for r in new[budget,task]],dtype=float);arrays['old_'+budget]=np.array([old[budget,task][i]['score'] for i in range(n)],dtype=float)
        labels=[r['image_id'] for r in new['low',task]] if task=='textvqa' else [input_records['low',task][i]['pixel_values']['sha256'] for i in range(n)]
        delta=(arrays['new_low']-arrays['old_low'])-(arrays['new_high']-arrays['old_high'])
        results[task]={**interval(delta,labels),'observed_rank_drop_old_pp':100*float((arrays['old_low']-arrays['old_high']).mean()),'observed_rank_drop_new_pp':100*float((arrays['new_low']-arrays['new_high']).mean())}
    result={'verified':True,'scope':'Post hoc difference-in-differences: (new-low minus old-low) minus (new-high minus old-high). Positive means a larger observed calibration gain at low CMC. Whole calibration changes include A8-to-A4 and loss; not a pure-loss interaction or independent confirmation.','results':results,'bootstrap_replicates':20000,'seed':20261204,'new_high_low_four_input_tensors_match':True,'source_sha256':source}
    (OUT/'calibration-budget-interaction.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
