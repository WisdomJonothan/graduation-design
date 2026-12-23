"""Answer shape and signed changes in TextVQA points, no score editing."""
from review_next import load,P,readrows,orig,json,os,sys,time
from collections import Counter
def norm(s):return ' '.join(s.lower().split())
def shape(x,y):
    x,y=norm(x),norm(y)
    if x==y:return 'same_text'
    if y and x.startswith(y):return 'shorter_prefix'
    if x and y.startswith(x):return 'longer_prefix'
    return 'other'
def lookup(rows):
    out={}
    for r in load('real/dev.json'):
        v=rows[r['id']]
        assert r['inputs']==v['inputs']
        for s,q in zip('ab',r['qids']):
            out[str(q)]=v['pred_'+s]
    assert len(out)==128
    return out
def analyze(a,b,sa,sb,teacher):
    assert a.keys()==b.keys()==sa.keys()==sb.keys()==teacher.keys()
    changes=[];totals={}
    old_extra=[q for q in a if shape(teacher[q],a[q])=='longer_prefix']
    for q in a:
        d=sb[q]-sa[q]
        kind=shape(a[q],b[q])
        if abs(d)<1e-8:direction='tied'
        else:direction='down' if d<0 else 'up'
        row=dict(id=q,before=a[q],after=b[q],kind=kind,delta=round(d,6),direction=direction)
        if a[q]!=b[q] or d:changes.append(row)
        grp=totals.setdefault(kind,dict(n=0,up=0,down=0,tied=0,points=0))
        grp['n']+=1;grp[direction]+=1;grp['points']+=d*100/128
    total=(sum(sb.values())-sum(sa.values()))*100/128
    assert abs(sum(s['points'] for s in totals.values())-total)<1e-6
    for s in totals.values():s['points']=round(s['points'],5)
    return dict(net=round(total,5),counts=totals,changes=changes,
                shortened_losses=[r['id'] for r in changes if r['kind']=='shorter_prefix' and r['direction']=='down'],
                bf_prefix_before=len(old_extra),became_bf_text=sum(norm(b[q])==norm(teacher[q]) for q in old_extra))
def main():
    source=load('real128_score.json')
    ref=lookup(orig('real','bf'))
    scores=load('real128_ablation.json') if P('real128_ablation.json').exists() else {}
    out={}
    for k,m in scores.items():
        if k.endswith('-base') or 'delta' not in m:continue
        if k.startswith('scan22/'):
            a=lookup(orig('real','mas'))
            sa={q:r['score'] for q,r in source['answers']['mas'].items()}
        else:
            a=lookup(readrows(P('retest22/real-base/rows.jsonl')))
            sa=scores['retest22/real-base']['per_question']
        b=lookup(readrows(P(k,'rows.jsonl')))
        result=analyze(a,b,sa,m['per_question'],ref)
        assert abs(m['delta']-result['net'])<.0001
        if k.startswith('scan22/'):
            # Describe the original five cases without changing the all-question result.
            ids=[str(q) for q in source['details']['mas']['extra_qids']]
            change=sum(m['per_question'][q]-sa[q] for q in ids)*100/128
            result.update(original_five_fixed=sum(norm(b[q])==norm(ref[q]) for q in ids),original_five_points=round(change,5))
        out[k]=result
    tmp=P('direction-'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(out,indent=2)+chr(10),encoding='utf8')
    tmp.replace('direction_review.json')
    print('analyzed',len(out),'of 8 real interventions',flush=True)
    return len(out)<8
if __name__=='__main__':
    for _ in range(720):
        if not main() or '--watch' not in sys.argv or P('STOP').exists():break
        time.sleep(45)
