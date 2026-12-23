"""Compare L27 with the same calibration and image list. Score all paired answers after generation."""
from pathlib import Path as P
from itertools import product
from statistics import mean
import os,sys,time,json
import pyarrow.parquet as pq
from lmms_eval.tasks.textvqa.utils import textvqa_process_results
from review_next import readrows,load
def score_answers(pairs,src,answers):
    score={};strict=set();preds={}
    assert len(answers)==len(pairs) and {r['id'] for r in pairs}==answers.keys()
    for r in pairs:
        z=answers[r['id']]
        assert z['inputs']==r['inputs']
        for i,k in enumerate('ab'):
            pred=z['pred_'+k]
            q=r['qids'][i];ref=src[q]
            assert ' '.join(ref['question'].lower().split())==r['question']
            assert (' '.join(pred.lower().split()) in r['accepted'][i])==z['ok_'+k]
            score[q]=textvqa_process_results(dict(answers=list(ref['answers']),question_id=q),[pred])['exact_match']
            preds[q]=pred
            if z['ok_'+k]:strict.add(q)
        assert z['pair']==(z['ok_a'] and z['ok_b'])
    return dict(score=score,strict=strict,preds=preds,pairs={k for k,r in answers.items() if r['pair']})
def comparison(a,b):
    assert a['score'].keys()==b['score'].keys()
    qs=list(a['score'])
    changes=[dict(q=q,before=a['preds'][q],after=b['preds'][q],points_before=a['score'][q],points_after=b['score'][q])
        for q in qs if a['score'][q]!=b['score'][q]]
    return dict(questions=len(qs),before=round(mean(a['score'].values())*100,5),after=round(mean(b['score'].values())*100,5),
        delta=round(mean(b['score'][q]-a['score'][q] for q in qs)*100,5),
        up=sum(r['points_after']>r['points_before'] for r in changes),down=sum(r['points_after']<r['points_before'] for r in changes),
        strict_images=[len(x['strict']) for x in (a,b)],pairs=[len(x['pairs']) for x in (a,b)],changes=changes)
def read_inputs():
    records={}
    for f in sorted(P('/homeC/wujiaheng/masquant-repro/data/textvqa-val').glob('validation-*.parquet')):
        for row in pq.read_table(f,columns=['question_id','question','answers','image_id']).to_pylist():
            q=row['question_id']
            assert q not in records and len(row['answers'])==10
            records[q]=row
    assert len(records)==5000
    return records
def paths(tag,arm):
    if tag=='real_next':return [P('confirm27',arm+'-'+k) for k in ('base','L27')]
    if arm=='mas':return [P(tag+'_runs/mas'),P('scan22',tag+'-L27')]
    return [P('retest22',tag+'-'+k) for k in ('base','L27')]
def main(records):
    seen=set();imgs=set();out={'complete':{},'failed':[],'pending':[]}
    for tag in ('real','real_next','small'):
        plan=P(tag,'dev.json')
        if not plan.exists():
            out['pending']+=[tag+'-'+arm for arm in ['mas','mas2']]
            continue
        pairs=load(plan)
        assert len(pairs)==(128 if tag=='real_next' else 64)
        if tag!='small':
            for item in pairs:
                for q in item['qids']:
                    img=records[q]['image_id']
                    assert img not in imgs and q not in seen
                    seen.add(q);imgs.add(img)
        for arm in ('mas','mas2'):
            key=tag+'-'+arm
            dirs=paths(tag,arm)
            if any(p.with_suffix('.failed').exists() for p in dirs):out['failed'].append(key);continue
            if not all((p/'done.json').is_file() for p in dirs):out['pending'].append(key);continue
            rows=[]
            for d,j in zip(dirs,[-1,27]):
                meta=load(d/'done.json')
                assert (meta['layer'],meta['arm'],meta['all']['n'])==(j,arm,len(pairs))
                records1=readrows(d/'rows.jsonl')
                assert len(records1)==len(pairs) and all(records1[r['id']]['inputs']==r['inputs'] for r in pairs)
                rows.append(records1)
            if tag=='small':
                out['complete'][key]=dict(strict_images=[sum(r['ok_'+s] for r in d.values() for s in 'ab') for d in rows],
                                          pairs=[sum(r['pair'] for r in d.values()) for d in rows])
            else:
                out['complete'][key]=comparison(*(score_answers(pairs,records,r) for r in rows))
    tmp=P('confirm27-status-'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+chr(10))
    tmp.replace('confirm27_status.json')
    print('done',list(out['complete']),'pending',out['pending'],'failed',out['failed'],flush=True)
    return bool(out['pending'])
if __name__=='__main__':
    records=read_inputs()
    for _ in range(540):
        if not main(records) or '--watch' not in sys.argv or P('STOP').exists():break
        time.sleep(40)
