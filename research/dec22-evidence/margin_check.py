"""Exploratory diagnostic: does a change in relative preference flag new pair failures?"""
from review_next import orig,P,json
from statistics import mean
from math import ceil
def diagnostic(scores,lost):
    bad=[v for i,v in scores.items() if i in lost]
    good=[v for i,v in scores.items() if i not in lost]
    n=ceil(len(scores)/4)
    cutoff=sorted(scores.values(),reverse=True)[n-1]
    flagged=[i for i in scores if scores[i]>=cutoff]
    return dict(flagged=len(flagged),flagged_lost=len(lost.intersection(flagged)),
        auc=round(mean((a>b)+0.5*(a==b) for a in bad for b in good),4) if good and bad else None)
def audit(case,ref,k):
    f,q=orig(case,ref),orig(case,k)
    assert f.keys()==q.keys() and len(f)==64
    assert all(f[i]['inputs']==q[i]['inputs'] for i in f)
    ok=[i for i in f if f[i]['pair']]
    lost={i for i in ok if not q[i]['pair']}
    return dict(bf_correct=len(ok),new_errors=len(lost),
        changed_margin=diagnostic({i:abs(q[i]['D']-f[i]['D']) for i in ok},lost),
        smaller_quant_margin=diagnostic({i:-q[i]['D'] for i in ok},lost),
        smaller_bf_margin=diagnostic({i:-f[i]['D'] for i in ok},lost),
        changed_order_lost=sum(not q[i]['sign'] and f[i]['sign'] for i in lost))
if __name__=='__main__':
    result={c:{k:audit(c,ref,k) for ref,k in [('bf','mas'),('splitbf','split')]} for c in ('small','real')}
    P('margin_check.json').write_text(json.dumps(result,indent=2)+chr(10),encoding='utf8')
    print(result)
