"""Report TextVQA scores of each completed real-image ablation and its matched baseline."""
import time
from review_next import json,P,load,readrows
def targets():
    return [P('scan22','real-L'+str(j)) for c,j in load('scan_jobs.json') if c=='real']+[P('retest22',k) for k in ['real-base','real-L0','real-L35']]
def report(complete):
    from score_real128 import all_rows,records,pairs,textvqa_process_results,summarize
    scores={'mas':{q:v['score'] for q,v in all_rows['mas'].items()}}
    for d in complete:
        meta=load(d/'done.json')
        j=-1 if d.name=='real-base' else int(d.name.split('-L')[1])
        assert meta['arm']==('mas' if d.parent.name=='scan22' else 'mas2') and meta['layer']==j
        answers=readrows(d/'rows.jsonl')
        assert len(answers)==64
        a={}
        for r in pairs:
            v=answers[r['id']]
            assert v['inputs']==r['inputs']
            for k,q in zip('ab',r['qids']):
                doc=dict(answers=list(records[q]['answers']),question_id=q)
                a[q]=textvqa_process_results(doc,[v['pred_'+k]])['exact_match']
        assert a.keys()==records.keys()
        scores[str(d)]=a
    res={}
    for d in complete:
        a=scores[str(d)]
        ref='mas' if d.parent.name=='scan22' else 'retest22/real-base'
        out=res[str(d)]={'score':summarize(a.values()),'reference':ref,'per_question':a}
        if ref in scores:
            b=scores[ref]
            out.update(before=summarize(b.values()),delta=summarize([a[q]-b[q] for q in a]),
                improved=sum(a[q]>b[q] for q in a),worse=sum(a[q]<b[q] for q in a))
    tmp=P('real128_ablation.tmp')
    tmp.write_text(json.dumps(res,indent=2,allow_nan=False)+chr(10),encoding='utf8')
    tmp.replace('real128_ablation.json')
    print('scored',len(complete),flush=True)
if __name__=='__main__':
    last=None
    for _ in range(360):
        complete=[d for d in targets() if (d/'done.json').exists()]
        failed=[d for d in targets() if d.with_suffix('.failed').exists()]
        if complete!=last:
            report(complete)
            last=complete
        if len(complete)+len(failed)==len(targets()) or P('STOP').exists():break
        time.sleep(45)
